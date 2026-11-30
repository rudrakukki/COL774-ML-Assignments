#!/usr/bin/env python3
"""Fit the joint English-Hindi topic model for Part C."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import diags
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from indicnlp.tokenize import indic_tokenize
except ImportError as exc:
    raise ImportError(
        "The Indic NLP tokenizer is required. Install it with "
        "`pip install indic-nlp-library`."
    ) from exc


ANCHOR_GROUPS = {
    "politics": {
        "government": ("government govt administration", "सरकार शासन प्रशासन"),
        "minister": ("minister ministers", "मंत्री मंत्रियों"),
        "prime": ("prime premier", "प्रधानमंत्री"),
        "president": ("president presidents", "राष्ट्रपति"),
        "election": ("election elections electoral", "चुनाव निर्वाचन"),
        "vote": ("vote votes voting voter", "वोट मतदान मतदाता"),
        "parliament": ("parliament parliamentary", "संसद"),
        "politics": ("politics political politician politicians", "राजनीति राजनीतिक राजनेता"),
        "party": ("party parties", "दल पार्टी"),
        "policy": ("policy policies", "नीति नीतियां"),
        "democracy": ("democracy democratic", "लोकतंत्र"),
        "campaign": ("campaign campaigns", "अभियान"),
        "opposition": ("opposition", "विपक्ष"),
        "cabinet": ("cabinet", "मंत्रिमंडल"),
        "mayor": ("mayor", "महापौर"),
        "candidate": ("candidate candidates", "उम्मीदवार प्रत्याशी"),
        "coalition": ("coalition", "गठबंधन"),
        "leader": ("leader leaders leadership", "नेता नेतृत्व"),
        "ministerial": ("ministerial", "मंत्रालय"),
        "constitution": ("constitution constitutional", "संविधान"),
        "legislator": ("legislator legislators legislation", "विधायक विधायिका"),
        "governor": ("governor", "राज्यपाल"),
    },
    "business": {
        "business": ("business businesses", "कारोबार व्यवसाय"),
        "economy": ("economy economic", "अर्थव्यवस्था आर्थिक"),
        "market": ("market markets", "बाजार"),
        "company": ("company companies", "कंपनी कंपनियां"),
        "bank": ("bank banks banking", "बैंक"),
        "rupee": ("rupee rupees", "रुपया रुपये"),
        "stock": ("stock stocks", "स्टॉक"),
        "share": ("share shares shareholder", "शेयर"),
        "trade": ("trade trading", "व्यापार"),
        "industry": ("industry industries industrial", "उद्योग औद्योगिक"),
        "inflation": ("inflation", "महंगाई मुद्रास्फीति"),
        "investment": ("investment investments investor investors", "निवेश निवेशक"),
        "finance": ("finance financial", "वित्त"),
        "profit": ("profit profits profitable", "मुनाफा लाभ"),
        "revenue": ("revenue", "राजस्व"),
        "tax": ("tax taxes taxation", "कर"),
        "budget": ("budget budgets", "बजट"),
        "export": ("export exports", "निर्यात"),
        "import": ("import imports", "आयात"),
        "startup": ("startup startups", "स्टार्टअप"),
        "corporate": ("corporate corporation", "कॉर्पोरेट"),
        "price": ("price prices pricing", "कीमत मूल्य"),
        "growth": ("growth", "विकास"),
        "recession": ("recession", "मंदी"),
        "currency": ("currency currencies", "मुद्रा"),
        "dollar": ("dollar dollars", "डॉलर"),
        "sales": ("sale sales", "बिक्री"),
        "factory": ("factory factories manufacturing", "कारखाना फैक्ट्री"),
        "debt": ("debt", "कर्ज ऋण"),
    },
    "sports": {
        "sport": ("sport sports sporting", "खेल"),
        "cricket": ("cricket cricketer cricketers", "क्रिकेट"),
        "football": ("football soccer", "फुटबॉल"),
        "match": ("match matches", "मैच मुकाबला"),
        "team": ("team teams", "टीम दल"),
        "player": ("player players", "खिलाड़ी"),
        "tournament": ("tournament tournaments", "टूर्नामेंट"),
        "championship": ("championship championships", "चैंपियनशिप"),
        "league": ("league leagues", "लीग"),
        "score": ("score scores scoring", "स्कोर"),
        "goal": ("goal goals", "गोल"),
        "wicket": ("wicket wickets", "विकेट"),
        "batsman": ("batsman batsmen batting", "बल्लेबाज बल्लेबाजी"),
        "bowler": ("bowler bowlers bowling", "गेंदबाज गेंदबाजी"),
        "captain": ("captain captains", "कप्तान"),
        "coach": ("coach coaches coaching", "कोच"),
        "athlete": ("athlete athletes athletics", "एथलीट"),
        "olympic": ("olympic olympics", "ओलंपिक"),
        "medal": ("medal medals", "पदक"),
        "tennis": ("tennis", "टेनिस"),
        "hockey": ("hockey", "हॉकी"),
        "badminton": ("badminton", "बैडमिंटन"),
        "basketball": ("basketball", "बास्केटबॉल"),
        "stadium": ("stadium stadiums", "स्टेडियम"),
        "innings": ("inning innings", "पारी"),
        "victory": ("victory victories", "जीत विजय"),
        "defeat": ("defeat defeated", "हार"),
        "race": ("race races racing", "दौड़"),
        "runner": ("runner runners", "धावक"),
    },
    "entertainment": {
        "film": ("film films filmmaker", "फिल्म"),
        "movie": ("movie movies", "मूवी"),
        "cinema": ("cinema cinematic", "सिनेमा"),
        "actor": ("actor actors", "अभिनेता"),
        "actress": ("actress actresses", "अभिनेत्री"),
        "singer": ("singer singers", "गायक गायिका"),
        "music": ("music musical musician musicians", "संगीत"),
        "song": ("song songs", "गीत गाना"),
        "album": ("album albums", "एल्बम"),
        "concert": ("concert concerts", "कंसर्ट"),
        "television": ("television tv", "टेलीविजन टीवी"),
        "bollywood": ("bollywood", "बॉलीवुड"),
        "hollywood": ("hollywood", "हॉलीवुड"),
        "director": ("director directors", "निर्देशक"),
        "producer": ("producer producers", "निर्माता"),
        "celebrity": ("celebrity celebrities", "सेलिब्रिटी"),
        "star": ("star stars", "सितारा"),
        "series": ("series", "श्रृंखला"),
        "drama": ("drama dramas", "नाटक"),
        "award": ("award awards", "पुरस्कार"),
        "festival": ("festival festivals", "महोत्सव"),
        "theatre": ("theatre theater", "रंगमंच"),
        "dance": ("dance dancer dancing", "नृत्य"),
        "artist": ("artist artists artistic", "कलाकार"),
        "comedy": ("comedy comedian", "कॉमेडी"),
        "documentary": ("documentary documentaries", "वृत्तचित्र"),
        "streaming": ("streaming", "स्ट्रीमिंग"),
    },
    "health": {
        "health": ("health healthcare", "स्वास्थ्य"),
        "hospital": ("hospital hospitals", "अस्पताल"),
        "doctor": ("doctor doctors", "डॉक्टर चिकित्सक"),
        "disease": ("disease diseases", "बीमारी रोग"),
        "virus": ("virus viruses", "वायरस"),
        "covid": ("covid coronavirus", "कोविड कोरोना"),
        "vaccine": ("vaccine vaccines vaccination", "टीका वैक्सीन टीकाकरण"),
        "patient": ("patient patients", "मरीज रोगी"),
        "treatment": ("treatment treatments treat", "इलाज उपचार"),
        "medical": ("medical medicine medicines", "चिकित्सा दवा"),
        "infection": ("infection infections", "संक्रमण"),
        "cancer": ("cancer cancers", "कैंसर"),
        "illness": ("illness illnesses", "बीमारी"),
        "outbreak": ("outbreak outbreaks", "प्रकोप"),
        "surgery": ("surgery surgical", "सर्जरी शल्यचिकित्सा"),
        "clinic": ("clinic clinics", "क्लिनिक"),
        "symptom": ("symptom symptoms", "लक्षण"),
        "diagnosis": ("diagnosis diagnose", "निदान"),
        "epidemic": ("epidemic epidemics", "महामारी"),
        "pandemic": ("pandemic pandemics", "महामारी"),
        "mental": ("mental", "मानसिक"),
        "blood": ("blood", "खून रक्त"),
        "death": ("death deaths", "मौत मृत्यु"),
        "nutrition": ("nutrition nutritional", "पोषण"),
        "medicine": ("medicines", "औषधि"),
    },
    "technology": {
        "science": ("science sciences scientific", "विज्ञान"),
        "technology": ("technology technologies tech", "तकनीक प्रौद्योगिकी"),
        "internet": ("internet online web", "इंटरनेट"),
        "digital": ("digital digitally", "डिजिटल"),
        "computer": ("computer computers computing", "कंप्यूटर"),
        "smartphone": ("smartphone smartphones", "स्मार्टफोन"),
        "phone": ("phone phones mobile", "फोन मोबाइल"),
        "application": ("app apps application applications", "ऐप"),
        "software": ("software", "सॉफ्टवेयर"),
        "hardware": ("hardware", "हार्डवेयर"),
        "artificial": ("artificial", "कृत्रिम"),
        "intelligence": ("intelligence", "बुद्धिमत्ता"),
        "robot": ("robot robots robotic robotics", "रोबोट"),
        "space": ("space spacecraft", "अंतरिक्ष"),
        "satellite": ("satellite satellites", "उपग्रह"),
        "rocket": ("rocket rockets", "रॉकेट"),
        "nasa": ("nasa", "नासा"),
        "scientist": ("scientist scientists", "वैज्ञानिक"),
        "innovation": ("innovation innovations", "नवाचार"),
        "cyber": ("cyber cybersecurity", "साइबर"),
        "algorithm": ("algorithm algorithms", "एल्गोरिदम"),
        "chip": ("chip chips", "चिप"),
        "semiconductor": ("semiconductor semiconductors", "सेमीकंडक्टर"),
        "quantum": ("quantum", "क्वांटम"),
        "laboratory": ("laboratory laboratories lab", "प्रयोगशाला"),
        "research": ("research researcher researchers", "अनुसंधान शोध"),
        "data": ("data database", "डेटा"),
        "invention": ("invention inventions", "आविष्कार"),
    },
    "education": {
        "education": ("education educational", "शिक्षा"),
        "school": ("school schools", "स्कूल विद्यालय"),
        "university": ("university universities", "विश्वविद्यालय"),
        "college": ("college colleges", "कॉलेज"),
        "student": ("student students", "छात्र विद्यार्थी"),
        "teacher": ("teacher teachers", "शिक्षक अध्यापक"),
        "exam": ("exam exams examination examinations", "परीक्षा"),
        "study": ("study studies studying", "पढ़ाई अध्ययन"),
        "classroom": ("classroom classrooms", "कक्षा"),
        "curriculum": ("curriculum curricula syllabus", "पाठ्यक्रम"),
        "admission": ("admission admissions", "दाखिला प्रवेश"),
        "scholarship": ("scholarship scholarships", "छात्रवृत्ति"),
        "campus": ("campus campuses", "परिसर"),
        "degree": ("degree degrees", "डिग्री"),
        "graduate": ("graduate graduates graduation", "स्नातक"),
        "learning": ("learning learner learners", "सीखना"),
        "course": ("course courses", "पाठ्यक्रम कोर्स"),
        "principal": ("principal principals", "प्रधानाचार्य"),
        "board": ("board boards", "बोर्ड"),
        "entrance": ("entrance", "प्रवेश"),
        "academic": ("academic academics", "शैक्षणिक"),
        "tuition": ("tuition", "ट्यूशन"),
        "lecture": ("lecture lectures", "व्याख्यान"),
    },
    "crime": {
        "crime": ("crime crimes criminal", "अपराध"),
        "police": ("police policeman officers", "पुलिस"),
        "arrest": ("arrest arrests arrested", "गिरफ्तार गिरफ्तारी"),
        "murder": ("murder murders murdered", "हत्या"),
        "rape": ("rape rapes", "बलात्कार"),
        "accused": ("accused", "आरोपी"),
        "suspect": ("suspect suspects", "संदिग्ध"),
        "investigation": ("investigation investigations investigate", "जांच"),
        "jail": ("jail jailed", "जेल"),
        "prison": ("prison prisons prisoner", "कारागार"),
        "judge": ("judge judges", "न्यायाधीश जज"),
        "trial": ("trial trials", "मुकदमा"),
        "charge": ("charge charges charged", "आरोप"),
        "conviction": ("conviction convicted", "दोषी सजा"),
        "theft": ("theft", "चोरी"),
        "robbery": ("robbery robberies", "डकैती"),
        "gang": ("gang gangs", "गिरोह"),
        "kidnapping": ("kidnapping kidnapped", "अपहरण"),
        "assault": ("assault assaults", "हमला"),
        "shooting": ("shooting shootings", "गोलीबारी"),
        "fraud": ("fraud frauds", "धोखाधड़ी"),
        "smuggling": ("smuggling smuggle", "तस्करी"),
        "raid": ("raid raids", "छापा"),
        "murderer": ("murderer murderers", "हत्यारा"),
    },
    "world": {
        "world": ("world worldwide", "दुनिया विश्व"),
        "international": ("international internationally", "अंतरराष्ट्रीय"),
        "global": ("global globally", "वैश्विक"),
        "nation": ("nation nations national", "राष्ट्र"),
        "foreign": ("foreign", "विदेश विदेशी"),
        "diplomacy": ("diplomacy diplomatic diplomat", "कूटनीति कूटनीतिक"),
        "border": ("border borders", "सीमा"),
        "refugee": ("refugee refugees", "शरणार्थी"),
        "migration": ("migration migrant migrants", "प्रवास प्रवासी"),
        "war": ("war wars", "युद्ध"),
        "attack": ("attack attacks attacked", "हमला हमले"),
        "military": ("military", "सैन्य"),
        "army": ("army armies", "सेना"),
        "troop": ("troop troops", "सैनिक"),
        "conflict": ("conflict conflicts", "संघर्ष"),
        "ceasefire": ("ceasefire", "युद्धविराम"),
        "peace": ("peace peaceful", "शांति"),
        "israel": ("israel israeli", "इजराइल इसराइल"),
        "palestine": ("palestine palestinian", "फिलिस्तीन"),
        "gaza": ("gaza", "गाजा"),
        "ukraine": ("ukraine ukrainian", "यूक्रेन"),
        "russia": ("russia russian", "रूस"),
        "china": ("china chinese", "चीन"),
        "america": ("america american usa", "अमेरिका"),
        "britain": ("britain british uk", "ब्रिटेन"),
        "iran": ("iran iranian", "ईरान"),
        "pakistan": ("pakistan pakistani", "पाकिस्तान"),
        "afghanistan": ("afghanistan afghan", "अफगानिस्तान"),
        "nato": ("nato", "नाटो"),
        "sanction": ("sanction sanctions", "प्रतिबंध"),
        "summit": ("summit summits", "शिखर सम्मेलन"),
    },
    "environment": {
        "climate": ("climate climatic", "जलवायु"),
        "weather": ("weather", "मौसम"),
        "flood": ("flood floods flooding", "बाढ़"),
        "rain": ("rain rainfall rainy", "बारिश वर्षा"),
        "storm": ("storm storms", "तूफान"),
        "earthquake": ("earthquake earthquakes", "भूकंप"),
        "disaster": ("disaster disasters", "आपदा"),
        "pollution": ("pollution pollutant", "प्रदूषण"),
        "environment": ("environment environmental", "पर्यावरण"),
        "temperature": ("temperature temperatures", "तापमान"),
        "heatwave": ("heatwave heatwaves", "लू"),
        "drought": ("drought droughts", "सूखा"),
        "forest": ("forest forests", "जंगल वन"),
        "wildlife": ("wildlife", "वन्यजीव"),
        "carbon": ("carbon", "कार्बन"),
        "emission": ("emission emissions", "उत्सर्जन"),
        "renewable": ("renewable", "नवीकरणीय"),
        "energy": ("energy", "ऊर्जा"),
        "solar": ("solar", "सौर"),
        "wind": ("wind", "पवन"),
        "ocean": ("ocean oceans", "महासागर"),
        "river": ("river rivers", "नदी"),
        "cyclone": ("cyclone cyclones", "चक्रवात"),
        "hurricane": ("hurricane hurricanes", "हरिकेन"),
        "wildfire": ("wildfire wildfires", "जंगलकीआग"),
        "landslide": ("landslide landslides", "भूस्खलन"),
        "conservation": ("conservation", "संरक्षण"),
        "biodiversity": ("biodiversity", "जैवविविधता"),
        "species": ("species", "प्रजाति"),
        "ecology": ("ecology ecological", "पारिस्थितिकी"),
    },
}

CATEGORIES = list(ANCHOR_GROUPS)
N_TOPICS = len(CATEGORIES)
TOP_WORDS_PER_TOPIC = 20
TOP_TOPICS_PER_DOCUMENT = 3


def build_lexicons():
    """Map each unambiguous English or Hindi anchor token to its shared pivot."""
    token_candidates = {}
    category_words = {category: [] for category in CATEGORIES}

    for category, concepts in ANCHOR_GROUPS.items():
        for pivot, (english_forms, hindi_forms) in concepts.items():
            category_words[category].append(pivot)
            for token in english_forms.split() + hindi_forms.split():
                token_candidates.setdefault(token, set()).add((pivot, category))

    token_to_pivot = {}
    token_to_category = {}
    for token, candidates in token_candidates.items():
        # Ambiguous spellings are left out instead of being assigned arbitrarily.
        if len(candidates) == 1:
            pivot, category = next(iter(candidates))
            token_to_pivot[token] = pivot
            token_to_category[token] = category

    return token_to_pivot, token_to_category, category_words


TOKEN_TO_PIVOT, TOKEN_TO_CATEGORY, CATEGORY_WORDS = build_lexicons()


def load_stopwords(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8") as stopword_file:
        return {
            line.strip().lower()
            for line in stopword_file
            if line.strip()
        }


def load_article(line: str, line_number: int, source: Path) -> dict[str, str]:
    try:
        article = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in {source} at line {line_number}: {exc}"
        ) from exc

    required_fields = ("id", "language", "title", "text")
    missing_fields = [
        field for field in required_fields
        if field not in article or article[field] is None
    ]
    if missing_fields:
        raise ValueError(
            f"Missing field(s) {missing_fields} in {source} at line {line_number}"
        )
    if not all(isinstance(article[field], str) for field in required_fields):
        raise ValueError(
            f"id, language, title and text must be strings (line {line_number})"
        )
    return article


def iter_articles(path: Path):
    """Read JSONL articles in file order."""
    with path.open("r", encoding="utf-8") as data_file:
        for line_number, line in enumerate(data_file, start=1):
            if not line.strip():
                raise ValueError(f"Blank line found in {path} at line {line_number}")
            yield load_article(line, line_number, path)


def get_language_code(article: dict[str, str]) -> str:
    language = article["language"].strip().lower()
    if language == "english":
        return "en"
    if language == "hindi":
        return "hi"
    raise ValueError(
        f"Unsupported language {article['language']!r} for article {article['id']!r}"
    )


def make_doc_text(article: dict[str, str]) -> str:
    """Apply the exact title/body concatenation rule from the assignment."""
    title = article["title"].strip()
    body = article["text"].strip()
    return (title + " " + body).replace("\n", " ").replace("\r", " ")


def tokenize_article(article: dict[str, str], stopwords: set[str]) -> list[str]:
    language_code = get_language_code(article)
    raw_tokens = indic_tokenize.trivial_tokenize(
        make_doc_text(article), lang=language_code
    )

    tokens = []
    for item in raw_tokens:
        token = item.lower().strip()
        has_letter = any(character.isalpha() for character in token)
        if len(token) >= 3 and token not in stopwords and has_letter:
            tokens.append(token)
    return tokens


def collect_residual_vocabulary(
    train_path: Path,
    stopwords: set[str],
    max_terms_per_language: int = 500,
) -> dict[str, set[str]]:
    """Keep frequent non-anchor terms separately for English and Hindi."""
    counts = {"en": Counter(), "hi": Counter()}
    for article in iter_articles(train_path):
        language_code = get_language_code(article)
        for token in tokenize_article(article, stopwords):
            if token not in TOKEN_TO_PIVOT:
                counts[language_code][token] += 1

    return {
        language_code: {
            token for token, _ in counter.most_common(max_terms_per_language)
        }
        for language_code, counter in counts.items()
    }


def make_feature_document(
    article: dict[str, str],
    stopwords: set[str],
    residual_vocabulary: dict[str, set[str]],
) -> str:
    """Represent an article with shared pivots, category anchors and residual terms."""
    language_code = get_language_code(article)
    tokens = tokenize_article(article, stopwords)

    pivot_counts = Counter()
    anchor_counts = Counter()
    residual_counts = Counter()

    for token in tokens:
        pivot = TOKEN_TO_PIVOT.get(token)
        if pivot is not None:
            pivot_counts[pivot] += 1
            category = TOKEN_TO_CATEGORY.get(token)
            if category is not None:
                anchor_counts[category] += 1
        elif token in residual_vocabulary[language_code]:
            residual_counts[token] += 1

    features = []
    for pivot, count in pivot_counts.items():
        features.extend([f"p_{pivot}"] * min(count, 3))

    for category, count in anchor_counts.items():
        features.extend([f"a_{category}"] * min(count, 2))

    language_prefix = "e" if language_code == "en" else "h"
    for token, count in residual_counts.items():
        features.extend([f"{language_prefix}_{token}"] * min(count, 2))

    return " ".join(features)


def feature_document_generator(path, stopwords, residual_vocabulary):
    for article in iter_articles(path):
        yield make_feature_document(article, stopwords, residual_vocabulary)


def scale_feature_columns(matrix, feature_names):
    """Give category anchors more weight and language-specific terms less weight."""
    weights = np.ones(len(feature_names), dtype=np.float64)
    for index, feature in enumerate(feature_names):
        if feature.startswith("a_"):
            weights[index] = 2.5
        elif feature.startswith(("e_", "h_")):
            weights[index] = 0.25

    return (matrix @ diags(weights, offsets=0, format="csr")).tocsr()


def align_components_to_anchors(nmf_components, vocabulary):
    """Use a one-to-one assignment to associate components with anchor groups."""
    affinity = np.zeros((N_TOPICS, N_TOPICS), dtype=np.float64)
    for category_index, category in enumerate(CATEGORIES):
        column = vocabulary.get(f"a_{category}")
        if column is not None:
            affinity[:, category_index] = nmf_components[:, column]

    component_indices, category_indices = linear_sum_assignment(-affinity)
    component_for_category = [-1] * N_TOPICS
    for component_index, category_index in zip(component_indices, category_indices):
        component_for_category[int(category_index)] = int(component_index)

    # Keep a fallback in case the number of categories and components changes.
    unused_components = [
        index for index in range(nmf_components.shape[0])
        if index not in component_for_category
    ]
    for category_index, component_index in enumerate(component_for_category):
        if component_index < 0:
            component_for_category[category_index] = unused_components.pop(0)

    return component_for_category


def decode_feature(feature: str) -> str | None:
    if feature.startswith("a_"):
        return None
    if feature.startswith(("p_", "e_", "h_")):
        return feature[2:]
    return feature


def get_topic_words(component, feature_names, category, limit=TOP_WORDS_PER_TOPIC):
    """Return pivot/residual terms in weight order, then fill from category pivots."""
    order = np.argsort(-component, kind="stable")
    words = []
    seen = set()

    # Shared pivot terms are listed before language-specific residual terms.
    ordered_indices = [
        int(index) for index in order
        if feature_names[int(index)].startswith("p_")
    ] + [
        int(index) for index in order
        if feature_names[int(index)].startswith(("e_", "h_"))
    ]

    for index in ordered_indices:
        word = decode_feature(feature_names[index])
        if word is None or word in seen:
            continue
        words.append(word)
        seen.add(word)
        if len(words) == limit:
            break

    for word in CATEGORY_WORDS[category]:
        if word not in seen:
            words.append(word)
            seen.add(word)
        if len(words) == limit:
            break

    if len(words) != limit:
        raise RuntimeError(
            f"Could not produce {limit} unique words for topic {category}; "
            f"only {len(words)} were found."
        )
    return words


def write_csv(path: Path, rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file, lineterminator="\n")
        writer.writerows(rows)


def run(
    train_path: Path,
    data_path: Path,
    stopwords_path: Path,
    output_folder_path: Path,
) -> None:
    output_folder_path.mkdir(parents=True, exist_ok=True)
    stopwords = load_stopwords(stopwords_path)

    print("Collecting frequent residual terms from the training set...", flush=True)
    residual_vocabulary = collect_residual_vocabulary(train_path, stopwords)
    print(
        "Residual vocabulary sizes: "
        f"English={len(residual_vocabulary['en'])}, "
        f"Hindi={len(residual_vocabulary['hi'])}",
        flush=True,
    )

    print("Building the joint English-Hindi TF-IDF matrix...", flush=True)
    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        min_df=2,
        max_df=0.99,
        max_features=5000,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float64,
    )
    training_matrix = vectorizer.fit_transform(
        feature_document_generator(train_path, stopwords, residual_vocabulary)
    )
    feature_names = vectorizer.get_feature_names_out().tolist()

    if training_matrix.shape[0] < N_TOPICS or training_matrix.shape[1] < N_TOPICS:
        raise ValueError(
            f"Part C needs at least {N_TOPICS} training documents and "
            f"{N_TOPICS} non-empty features; got matrix shape {training_matrix.shape}."
        )

    training_matrix = scale_feature_columns(training_matrix, feature_names)
    print(
        f"Fitting NMF to {training_matrix.shape[0]:,} documents and "
        f"{training_matrix.shape[1]:,} features ({N_TOPICS} topics)...",
        flush=True,
    )

    nmf = NMF(
        n_components=N_TOPICS,
        init="nndsvda",
        solver="cd",
        beta_loss="frobenius",
        max_iter=180,
        tol=1e-4,
        random_state=42,
        alpha_W=0.0,
        alpha_H=0.0,
        l1_ratio=0.0,
    )
    # fit_transform both fits the model and produces training-document weights.
    nmf.fit_transform(training_matrix)
    component_for_category = align_components_to_anchors(
        np.asarray(nmf.components_, dtype=np.float64),
        vectorizer.vocabulary_,
    )

    print("Writing the topic word lists...", flush=True)
    topic_rows = []
    for category_index, category in enumerate(CATEGORIES):
        component_index = component_for_category[category_index]
        words = get_topic_words(
            nmf.components_[component_index],
            feature_names,
            category,
            limit=TOP_WORDS_PER_TOPIC,
        )
        topic_rows.append(words)
    write_csv(output_folder_path / "topics_C.csv", topic_rows)

    print("Inferring topics for the supplied test data...", flush=True)
    # The vectorizer and NMF model are not refitted on test articles.
    test_articles = list(iter_articles(data_path))
    test_ids = [article["id"] for article in test_articles]
    test_feature_documents = [
        make_feature_document(article, stopwords, residual_vocabulary)
        for article in test_articles
    ]
    test_matrix = vectorizer.transform(test_feature_documents)
    test_matrix = scale_feature_columns(test_matrix, feature_names)
    test_document_weights = nmf.transform(test_matrix)

    # Reorder the columns so output topic IDs follow CATEGORIES.
    category_weights = test_document_weights[:, component_for_category]
    top_topics = np.argsort(
        -category_weights, axis=1, kind="stable"
    )[:, :TOP_TOPICS_PER_DOCUMENT]
    document_rows = [
        [article_id, int(topics[0]), int(topics[1]), int(topics[2])]
        for article_id, topics in zip(test_ids, top_topics)
    ]
    write_csv(output_folder_path / "doc_topics_C.csv", document_rows)

    print("Part C is complete. Files written:", flush=True)
    print(f"  {output_folder_path / 'topics_C.csv'}", flush=True)
    print(f"  {output_folder_path / 'doc_topics_C.csv'}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit a joint English-Hindi topic model for Part C."
    )
    parser.add_argument(
        "--train_path", required=True, type=Path, help="Path to train.jsonl"
    )
    parser.add_argument(
        "--data_path", required=True, type=Path, help="Path to test/data JSONL"
    )
    parser.add_argument(
        "--stopwords_path", required=True, type=Path, help="Path to stopwords.txt"
    )
    parser.add_argument(
        "--output_folder_path", required=True, type=Path, help="Directory for output files"
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        arguments = parse_args()
        run(
            arguments.train_path,
            arguments.data_path,
            arguments.stopwords_path,
            arguments.output_folder_path,
        )
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise
