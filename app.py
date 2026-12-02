"""Smart Support Assistant – paprasta Streamlit sąsaja.

Naudoja „Klientų užklausų klasifikavimas.ipynb“ 12 skyriuje išsaugotus modelius:
- issaugoti_modeliai/category_modelis.joblib – kategorijų modelis (+ TF-IDF vektorizatorius);
- issaugoti_modeliai/urgency_modelis.joblib  – skubumo modelis (+ TF-IDF vektorizatorius);
- issaugoti_modeliai/modeliu_informacija.json – metrikos ir pasirinktas sentimentų metodas.
Modeliai čia nemokomi; naujai užklausai taikomas tik transform ir predict.

Paleidimas:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import streamlit as st

from preprocessing import apdoroti_teksta, nustatyti_sentimenta

MODELIU_APLANKAS = Path(__file__).parent / "issaugoti_modeliai"
UZDUOTYS = ["category", "urgency"]

# Rekomenduojamas skyrius parenkamas fiksuota taisykle pagal prognozuotą kategoriją
# (tai ne atskirai apmokytas modelis).
DEPARTMENTS = {
    "billing": "Billing & Payments",
    "technical": "Technical Support",
    "account": "Account Management",
    "feature_request": "Product Development",
    "other": "General Support",
}
CATEGORY_NAMES = {
    "billing": "Billing",
    "technical": "Technical",
    "account": "Account",
    "feature_request": "Feature Request",
    "other": "Other",
}
SENTIMENT_COLORS = {  # (teksto spalva, fono spalva)
    "positive": ("#116329", "#dafbe1"),
    "neutral": ("#57606a", "#eaeef2"),
    "negative": ("#a40e26", "#ffebe9"),
}


@st.cache_resource(show_spinner="Loading the models...")
def load_models():
    # Įkeliama vieną kartą ir laikoma atmintyje – modeliai nemokomi iš naujo.
    modeliai = {uzduotis: joblib.load(MODELIU_APLANKAS / f"{uzduotis}_modelis.joblib") for uzduotis in UZDUOTYS}
    informacija = json.loads((MODELIU_APLANKAS / "modeliu_informacija.json").read_text(encoding="utf-8"))
    sbert_model = None
    if any(modelis["vektorizavimas"] == "Sentence-BERT" for modelis in modeliai.values()):
        from sentence_transformers import SentenceTransformer
        pavadinimas = next(m["sbert_modelio_pavadinimas"] for m in modeliai.values() if "sbert_modelio_pavadinimas" in m)
        sbert_model = SentenceTransformer(pavadinimas, device="cpu")
    return modeliai, informacija, sbert_model


def analyze_ticket(tekstas, modeliai, informacija, sbert_model):
    # Ta pati logika kaip notebook 13 skyriaus analyze_ticket().
    zodziai_be_stop, apdorotas_tekstas = apdoroti_teksta(tekstas)
    rezultatas = {}
    for uzduotis in UZDUOTYS:
        modelis = modeliai[uzduotis]
        if modelis["vektorizavimas"] == "TF-IDF":
            x = modelis["vektorizatorius"].transform([apdorotas_tekstas])
        else:
            x = sbert_model.encode([tekstas])
            if "skalerius" in modelis:
                x = modelis["skalerius"].transform(x)
        tikimybes = modelis["klasifikatorius"].predict_proba(x)[0]
        rezultatas[uzduotis] = modelis["klasifikatorius"].classes_[tikimybes.argmax()]
        rezultatas[f"{uzduotis}_probability"] = float(tikimybes.max())
    rezultatas["department"] = DEPARTMENTS[rezultatas["category"]]
    rezultatas["sentiment"] = nustatyti_sentimenta(zodziai_be_stop, informacija["sentimentu_metodas"])
    return rezultatas


def card(label, value, detail="", value_color="#1f2328", background="#ffffff"):
    return f"""
    <div class="result-card" style="background:{background}">
        <div class="card-label">{label}</div>
        <div class="card-value" style="color:{value_color}">{value}</div>
        <div class="card-detail">{detail}</div>
    </div>
    """


st.set_page_config(page_title="Smart Support Assistant", page_icon="💬", layout="centered")
st.markdown(
    """
    <style>
    .result-card {border: 1px solid #d0d7de; border-radius: 12px; padding: 16px 18px;
                  margin-bottom: 12px; min-height: 112px;}
    .card-label {font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; color: #57606a;}
    .card-value {font-size: 1.45rem; font-weight: 650; margin: 6px 0 4px 0;}
    .card-detail {font-size: 0.85rem; color: #57606a;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Smart Support Assistant")
st.write("Enter a customer support message to automatically analyze and classify it.")

modeliai, informacija, sbert_model = load_models()

ticket_text = st.text_area(
    "Customer message (English)",
    height=160,
    placeholder="e.g. I was charged twice for my subscription and I want my money back immediately.",
)

if st.button("Analyze Ticket", type="primary", use_container_width=True):
    if not ticket_text.strip():
        st.warning("Please enter a customer message before analyzing.")
    else:
        result = analyze_ticket(ticket_text, modeliai, informacija, sbert_model)
        text_color, background = SENTIMENT_COLORS[result["sentiment"]]

        left, right = st.columns(2)
        with left:
            st.markdown(card("Predicted Category", CATEGORY_NAMES[result["category"]],
                             f"Model confidence: {result['category_probability']:.0%}"),
                        unsafe_allow_html=True)
            st.markdown(card("Sentiment", result["sentiment"].capitalize(), informacija["sentimentu_metodas"],
                             value_color=text_color, background=background),
                        unsafe_allow_html=True)
        with right:
            st.markdown(card("Recommended Department", result["department"],
                             "Rule-based mapping from the category"),
                        unsafe_allow_html=True)
            st.markdown(card("Urgency", result["urgency"].capitalize(),
                             f"Model confidence: {result['urgency_probability']:.0%}"),
                        unsafe_allow_html=True)

        kategorija, skubumas = informacija["category"], informacija["urgency"]
        st.caption(
            f"Category: {kategorija['vektorizavimas']} + {kategorija['modelis']} "
            f"(test accuracy {kategorija['accuracy']:.1%}). "
            f"Urgency: {skubumas['vektorizavimas']} + {skubumas['modelis']} "
            f"(test accuracy {skubumas['accuracy']:.1%}). "
            f"Sentiment: {informacija['sentimentu_metodas']}."
        )
