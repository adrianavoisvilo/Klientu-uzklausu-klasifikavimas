"""Teksto apdorojimas ir sentimentų analizė Smart Support Assistant sąsajai.

Kodas atitinka „Klientų užklausų klasifikavimas.ipynb“:
- apdoroti_teksta()      – 3 ir 5 skyriai (13 skyriaus funkcija apdoroti_teksta);
- nustatyti_sentimenta() – 4 skyrius (13 skyriaus funkcija nustatyti_sentimenta).
"""
import nltk
import spacy
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob

for resursas, kelias in [("punkt_tab", "tokenizers/punkt_tab"), ("stopwords", "corpora/stopwords"),
                         ("vader_lexicon", "sentiment/vader_lexicon.zip")]:
    try:
        nltk.data.find(kelias)
    except LookupError:
        nltk.download(resursas, quiet=True)

nlp = spacy.load("en_core_web_sm")
sid = SentimentIntensityAnalyzer()

# 3.3 skyrius: stop words, paliekant svarbius žodžius ir neiginius
my_stopwords = set(stopwords.words("english"))
paliekami_zodziai = ["again", "but", "no", "not", "now", "more", "most", "too", "very", "nor", "never", "none", "nothing",
    "nobody", "nowhere", "neither", "without", "cannot"]
for zodis in paliekami_zodziai:
    my_stopwords.discard(zodis)


def apdoroti_teksta(tekstas):
    # 3.2: šalinami skaičiai, tarpai, skyrybos ženklai, simboliai, X
    doc = nlp(tekstas)
    tekstas_be_zymiu = " ".join(token.text for token in doc if token.pos_ not in ("NUM", "SPACE", "PUNCT", "SYM", "X"))
    # 3.3: šalinami stop words
    zodziai_be_stop = [zodis for zodis in nltk.word_tokenize(tekstas_be_zymiu) if zodis.lower() not in my_stopwords]
    # 5.2: žodžių pagrindinės formos
    pagrindines_formos = [token.lemma_ for token in nlp(" ".join(zodziai_be_stop))]
    return zodziai_be_stop, " ".join(pagrindines_formos)


def nustatyti_sentimenta(zodziai_be_stop, metodas):
    # 4.1: sentimentas nustatomas tekstui be stop words
    tekstas = " ".join(zodziai_be_stop)

    if metodas == "VADER":
        compound = sid.polarity_scores(tekstas)["compound"]
        if compound >= 0.05:
            return "positive"
        if compound <= -0.05:
            return "negative"
        return "neutral"

    polarity = TextBlob(tekstas).sentiment.polarity
    if polarity > 0:
        return "positive"
    if polarity < 0:
        return "negative"
    return "neutral"
