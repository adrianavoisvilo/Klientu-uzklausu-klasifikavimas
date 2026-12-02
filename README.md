# Smart Support Assistant – klientų užklausų klasifikavimas

Sistema pagal kliento parašytą anglišką užklausą nustato jos **kategoriją** (`billing`, `technical`, `account`, `feature_request`, `other`), **skubumą** (`low`, `medium`, `high`) ir **sentimentą** (`positive`, `neutral`, `negative`), o pagal kategoriją rekomenduoja aptarnavimo skyrių.

- **Kodas ir rezultatai:** [Klientų užklausų klasifikavimas.ipynb](Klientų%20užklausų%20klasifikavimas.ipynb).
- **Paaiškinimai:** šiame README. Skyrių numeracija sutampa su notebook'u.
- **Vartotojo sąsaja:** [app.py](app.py) (Streamlit).

Visi žemiau pateikti skaičiai gauti paleidus notebook'ą nuo pradžios iki pabaigos (`random_state=42`, todėl pakartotinai paleidus jie nesikeičia).

---

## Projekto struktūra

```text
├── Klientų užklausų klasifikavimas.ipynb   # visa analizė: kodas + rezultatai
├── app.py                                  # Streamlit vartotojo sąsaja
├── preprocessing.py                        # notebook'o teksto apdorojimo ir sentimento funkcijos sąsajai
├── requirements.txt                        # reikalingos bibliotekos
├── duomenys.csv                            # visi 2 000 įrašų (sukuria notebook'as)
├── data/
│   └── manual_sentiment_annotation.csv     # 50 užklausų, įvertintų rankiniu būdu
├── issaugoti_modeliai/
│   ├── category_modelis.joblib             # kategorijų modelis + TF-IDF vektorizatorius
│   ├── urgency_modelis.joblib              # skubumo modelis + TF-IDF vektorizatorius
│   └── modeliu_informacija.json            # test metrikos ir pasirinktas sentimentų metodas
└── .streamlit/config.toml                  # šviesi sąsajos tema
```

---

## 1. Duomenų įkėlimas

Naudojamas [TriageIQ](https://huggingface.co/datasets/coldstart88/triageiq-dataset) duomenų rinkinys: 2 000 angliškų klientų užklausų su etiketėmis `category`, `sentiment` ir `urgency`. Rinkinys pateiktas jau padalytas į `train` (1 399), `validation` (299) ir `test` (302) aibes. Visos trys aibės sujungiamos į vieną lentelę ir išsaugomos `duomenys.csv`.

Svarbu: rinkinys yra **sintetinis**. Tekstus ir etiketes sugeneravo kalbos modelis (Claude Sonnet 4.6), o žmonės etikečių netikrino.

## 2. Duomenų pirminis apdorojimas

**2.1. Tuščios reikšmės.** Tuščių reikšmių nėra.

**2.2. Pasikartojančios reikšmės.** Sujungtuose duomenyse randami **2 dublikatai**:
- *„omg THANK YOU for fixing that double charge so fast…“* du kartus pasikartoja `train` aibėje;
- *„hey @support any chance you could add a dark mode option?…“* yra ir `train`, ir `test` aibėje.

Tikrinant aibes atskirai, antrasis dublikatas nepastebimas, nors būtent jis pavojingesnis. Tai **duomenų nutekėjimas** (*data leakage*): modelis būtų testuojamas su pavyzdžiu, kurį matė mokydamasis. Todėl aibės sujungiamos, dublikatai pašalinami (lieka **1 998** įrašai), o padalijimas atliekamas iš naujo (6 skyrius).

**2.3. Klasių pasiskirstymas.** Visos etiketės subalansuotos:
- kategorijos – po 398–402 įrašus;
- sentimentai – po 663–670;
- skubumo lygiai – po 664–669.

## 3. Teksto apdorojimas

**3.1. Tokenizavimas.** Tekstas skaidomas į žodžius ir skyrybos ženklus su NLTK `word_tokenize`.

**3.2. Simbolių šalinimas.** spaCy (`en_core_web_sm`) kiekvienam žodžiui priskiria kalbos dalies žymą. Šalinamos žymos `NUM` (skaičiai), `SPACE` (tarpai), `PUNCT` (skyryba), `SYM` (simboliai) ir `X` (neatpažinti žodžiai).

**3.3. Stop words.** Šalinami dažni tarnybiniai žodžiai iš NLTK sąrašo (tekstuose rasta 116 skirtingų). **Paliekami žodžiai, kurie keičia sakinio prasmę:**
- neiginiai: `no`, `not`, `nor`, `never`, `none`, `nothing`, `nobody`, `nowhere`, `neither`, `without`, `cannot`;
- `again`, `but`, `now`, `more`, `most`, `too`, `very`.

Be neiginių sakinys *„it's not working“* virstų *„working“*, ir jo prasmė pasikeistų į priešingą. Sutrumpinimų neiginiai taip pat išlieka: tokenizatorius `can't` skaido į `ca` + `n't`, o `n't` nėra stop words sąraše.

## 4. Sentimentų analizė

### 4.1. VADER ir TextBlob

Sentimentas nustatomas dviem žodynais pagrįstais metodais. Jie nemokomi su mūsų duomenimis. Abu taikomi tekstui po 3 skyriaus apdorojimo (be skyrybos ir stop words, su paliktais neiginiais).

- **VADER** (NLTK) – žodynas + taisyklės, sukurtas socialinių tinklų tekstams. `compound ≥ 0,05` → positive, `≤ −0,05` → negative, kitaip – neutral.
- **TextBlob** – žodynas, daugiausia būdvardžių. `polarity > 0` → positive, `< 0` → negative, `= 0` → neutral.

Palyginimas su duomenų rinkinio etiketėmis (1 998 užklausos). Etiketės sugeneruotos automatiškai, todėl tai **sutapimas**, o ne tikslumas.

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| VADER | 0,506 | 0,526 | 0,506 | 0,483 |
| TextBlob | 0,506 | 0,502 | 0,506 | 0,487 |

Abu metodai per dažnai spėja `positive`: VADER – 1 113 kartų, TextBlob – 1 015 kartų, nors rinkinyje tokių etikečių yra 665.

### 4.2. Palyginimas su žmogaus įvertinimu

Projekto autoriai rankiniu būdu įvertino 50 atsitiktinių užklausų (`data/manual_sentiment_annotation.csv`): 29 negative, 10 neutral, 11 positive.

| Kas lyginama su žmogumi | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Duomenų rinkinio etiketės | 0,66 | 0,797 | 0,66 | 0,679 |
| **TextBlob** | **0,52** | **0,682** | **0,52** | **0,520** |
| VADER | 0,42 | 0,503 | 0,42 | 0,419 |

- **Duomenų rinkinio etiketės su žmogumi sutampa tik 66 %.** Pagrindinis skirtumas: 14 iš 29 žmogaus neigiamais įvertintų tekstų rinkinyje pažymėti `neutral`. Etiketės nėra patikima „tiesa“, todėl jos naudojamos tik palyginimui.
- **Su žmogumi geriau sutampa TextBlob**, todėl jis naudojamas naujoms užklausoms (13 skyrius ir sąsaja).
- **Bent vienas vertinimas nesutampa su žmogumi** 38 iš 50 užklausų. Dažniausios priežastys:
  - neigiama situacija aprašyta faktais, be emocinių žodžių (*„my refund still hasn't shown up after 8 days“*);
  - žodynuose teigiami žodžiai, kurie klientų aptarnavime dažni ir skunduose (`like`, `support`, `please`, `help`);
  - ironija ir slengas.

## 5. Žodžių šaknys ir pagrindinės formos

**5.1. Žodžių šaknys (stemming, Porter).** Žodžiui nukerpama galūnė, todėl dažnai gaunami neegzistuojantys žodžiai: `every` → `everi`, `delivery` → `deliveri`, `honestly` → `honestli`.

**5.2. Pagrindinės formos (lemmatizavimas, spaCy).** Grąžinama tikra žodyno forma: `waiting` → `wait`, `lost` → `lose`, `helped` → `help`. Toliau naudojamos **pagrindinės formos**. Iš jų sudaromas stulpelis `apdorotas_tekstas`, kuris paduodamas TF-IDF.

## 6. Duomenų padalinimas

1 998 įrašai padalyti su `train_test_split`, **stratifikuojant pagal kategoriją** (`random_state=42`):

| Aibė | Įrašų | Dalis | Paskirtis |
|---|---|---|---|
| Mokymo | 1 398 | 70 % | modeliams apmokyti |
| Validavimo | 300 | 15 % | geriausiam deriniui pasirinkti |
| Testavimo | 300 | 15 % | tik galutiniam įvertinimui |

## 7. Vektorizavimas: TF-IDF ir Sentence-BERT

Modeliai dirba tik su skaičiais, todėl kiekviena užklausa paverčiama vektoriumi. Lyginami du būdai:
- **TF-IDF** – pagrindinis, juo grindžiami galutiniai modeliai;
- **Sentence-BERT** – naudojamas tik palyginimui ir parodymui.

**7.1. TF-IDF** (*term frequency × inverse document frequency*) – žodžio svoris didelis, kai žodis dažnas **šiame** tekste, bet retas **kituose**.
- Parametrai: `ngram_range=(1, 2)` (žodžiai ir žodžių poros), `max_features=5000`.
- Įvestis – `apdorotas_tekstas`.
- Vektorizatorius mokomas (`fit`) **tik su mokymo aibe**. Validavimo ir testavimo aibėms taikomas tik `transform`, kad nebūtų duomenų nutekėjimo.

**7.2. Sentence-BERT** (`all-MiniLM-L6-v2`) – iš anksto apmokytas BERT tipo neuroninis tinklas.
- Kiekvieną sakinį paverčia **384 skaičių** vektoriumi, kuris atspindi sakinio prasmę.
- Įvestis – originalus tekstas.
- Modelis nemokomas su mūsų duomenimis.

## 8. Klasifikavimo modeliai

Sprendžiamos dvi užduotys – **kategorija** ir **skubumas**. Abiem naudojamos duomenų rinkinio etiketės. Kiekvienai apmokomi 4 deriniai: 2 vektorizavimo būdai × 2 modeliai (numatytieji parametrai):

- **Multinomial Naive Bayes** – tikimybinis modelis, darantis prielaidą, kad požymiai nepriklausomi. Su BERT vektoriais naudojamas `MinMaxScaler`, nes MultinomialNB negali dirbti su neigiamomis reikšmėmis. Reikšmės perskaičiuojamos į [0, 1], o skaleris mokomas tik su mokymo aibe.
- **Logistic Regression** – kiekvienam požymiui ir klasei išmoksta svorį, o svorių sumą paverčia tikimybėmis.

Visų derinių rezultatai pateikiami palyginimui. Galutinis modelis renkamas **iš TF-IDF derinių** pagal F1 (weighted) su validavimo duomenimis.

## 9. Kategorijų klasifikavimas

### 9.1. Rezultatai su validavimo duomenimis

| Vektorizavimas | Modelis | Accuracy | F1 (weighted) |
|---|---|---|---|
| TF-IDF | Naive Bayes | 0,857 | 0,855 |
| **TF-IDF** | **Logistic Regression** | **0,867** | **0,866** |
| Sentence-BERT | Naive Bayes | 0,870 | 0,868 |
| Sentence-BERT | Logistic Regression | 0,917 | 0,916 |

F1 pagal kategorijas:

| Kategorija | TF-IDF + NB | TF-IDF + LR | BERT + NB | BERT + LR |
|---|---|---|---|---|
| account | 0,814 | 0,828 | 0,852 | 0,906 |
| billing | 0,882 | 0,933 | 0,943 | 0,943 |
| feature_request | 0,959 | 0,943 | 0,896 | 0,943 |
| other | 0,772 | 0,793 | 0,793 | 0,875 |
| technical | 0,847 | 0,833 | 0,857 | 0,912 |

### 9.2. Geriausio derinio pasirinkimas

Pasirinktas **TF-IDF + Logistic Regression**, geriausias iš TF-IDF derinių (F1 0,866).

Didžiausią tikslumą pasiekė **Sentence-BERT + Logistic Regression** (F1 0,916, ≈ 5 p. p. daugiau). Ypač geriau jis atpažįsta `account`, `other` ir `technical`. BERT vektoriai perteikia sakinio prasmę, todėl geriau atskiriamos persidengiančios kategorijos.

Nepaisant to, pagrindiniu pasirinktas TF-IDF:
- **paaiškinamumas** – galima parodyti, kurie žodžiai lėmė sprendimą, o BERT vektorius yra 384 skaičiai be aiškios prasmės;
- **naudoja atliktą teksto apdorojimą** (3 ir 5 skyriai), o BERT dirba su originaliu tekstu;
- **paprastumas** – nereikia neuroninio tinklo ir torch bibliotekos, sąsaja veikia greitai.

## 10. Skubumo klasifikavimas

### 10.1. Rezultatai su validavimo duomenimis

| Vektorizavimas | Modelis | Accuracy | F1 (weighted) |
|---|---|---|---|
| TF-IDF | Naive Bayes | 0,647 | 0,637 |
| **TF-IDF** | **Logistic Regression** | **0,687** | **0,684** |
| Sentence-BERT | Naive Bayes | 0,503 | 0,492 |
| Sentence-BERT | Logistic Regression | 0,640 | 0,640 |

### 10.2. Geriausio derinio pasirinkimas

Pasirinktas **TF-IDF + Logistic Regression**. Skubumui jis geriausias iš visų keturių derinių.

Tikėtina priežastis: skubumą nusako konkretūs žodžiai (*asap*, *today*, *immediately*, *no rush*), o TF-IDF juos išlaiko kaip atskirus požymius. Sentence-BERT vektorius labiau atspindi bendrą sakinio prasmę.

Visų derinių rezultatai gerokai žemesni nei kategorijų, nes riba tarp `low` ir `medium` subjektyvi.

## 11. Įvertinimas su testavimo duomenimis

Su testavimo duomenimis vertinami tik pasirinkti modeliai.

### 11.1. Kategorija

TF-IDF + Logistic Regression: **accuracy 0,857**, precision 0,859, recall 0,857, F1 0,858. Klaidingai priskirtos 43 užklausos iš 300.

| Kategorija | F1 |
|---|---|
| billing | 0,940 |
| technical | 0,803 |
| account | 0,774 |
| feature_request | 0,967 |
| other | 0,803 |

- **Lengviausiai** atpažįstamos `feature_request` ir `billing`, nes jose daug specifinių žodžių. **Sunkiausiai** – `account`.
- **Klaidų pobūdis:**
  - paskyros problemos painiojamos su `technical` ir `other`;
  - padėkos po išspręstos problemos (*„fixed everything 💯“*) priskiriamos su problema susijusiai kategorijai.
- Dalis klaidų kyla iš nenuoseklių etikečių: panašūs tekstai apie užrakintą paskyrą rinkinyje pažymėti skirtingomis kategorijomis.

### 11.2. Skubumas

TF-IDF + Logistic Regression: **accuracy 0,663**, precision 0,653, recall 0,663, F1 0,656. Klaidingai priskirta 101 užklausa iš 300. Tai maždaug du kartus daugiau nei atsitiktinis spėjimas tarp trijų klasių (≈ 0,33).

| Skubumas | F1 |
|---|---|
| high | 0,868 |
| low | 0,578 |
| medium | 0,538 |

`high` atpažįstamas gerai, o `low` ir `medium` dažnai painiojami tarpusavyje.

## 12. Modelių išsaugojimas

Abu pasirinkti modeliai išsaugoti su `joblib` į aplanką `issaugoti_modeliai/`. Kiekviename faile kartu su klasifikatoriumi saugomas ir **tas pats TF-IDF vektorizatorius**, su kuriuo modelis buvo apmokytas, todėl jie visada naudojami kartu. Naujai užklausai vektorizatoriui taikomas tik `transform`.

`modeliu_informacija.json` saugo pasirinktus derinius, jų testavimo metrikas ir sentimentų metodą (TextBlob). Notebook'e patikrinta, kad įkelti modeliai duoda tas pačias prognozes kaip prieš išsaugojimą.

## 13. Naujų užklausų testavimas

- **Apdorojimo funkcija.** `apdoroti_teksta()` naujai užklausai atlieka tuos pačius žingsnius kaip 3 ir 5 skyriai. Patikrinta, kad visiems 1 998 tekstams ji duoda lygiai tą patį `apdorotas_tekstas`.
- **Sentimento funkcija.** `nustatyti_sentimenta()` taiko pasirinktą metodą taip pat kaip 4 skyriuje.
- **`analyze_ticket(tekstas)`** grąžina kategoriją, skubumą (abu su modelio tikimybe) ir sentimentą:

| Užklausa | Kategorija | Skubumas | Sentimentas |
|---|---|---|---|
| I was charged twice for my subscription and I want my money back. | billing (0,824) | high (0,467) | neutral |
| The application crashes every time I try to upload a file. | technical (0,682) | medium (0,515) | neutral |
| I cannot log in to my account. | account (0,835) | high (0,381) | neutral |
| It would be great if you added a dark mode. | feature_request (0,925) | low (0,528) | positive |
| I have a general question about your company. | other (0,369) | low (0,407) | positive |
| Where is my package? … nobody answers my emails. | other (0,631) | low (0,388) | neutral |

- **Kategorijos** visos teisingos. Mažiausiai modelis tikras dėl bendro klausimo, nes jame nėra kategorijai būdingų žodžių.
- **Skubumo** tikimybės mažesnės: modelis dažnai abejoja tarp dviejų lygių.
- **Sentimentas.** Skundai be emocinių žodžių gauna `neutral` (žr. 4.2).

---

## Apribojimai

- **Sintetiniai duomenys.** Tekstai ir etiketės sugeneruoti vieno kalbos modelio, etiketės nepatikrintos žmonių. Rezultatai rodo sutapimą su šiomis etiketėmis, o ne realų tikslumą. Tai ypač svarbu skubumui, nes jo sąvoka subjektyvi.
- **Rankinis vertinimas** atliktas tik su 50 užklausų.
- **Validavimo ir testavimo aibės mažos** (po 300), todėl 1–2 p. p. skirtumai tarp modelių nėra patikimi.
- **Sentimentų metodai** sukurti bendram tekstui, o ne klientų aptarnavimo kalbai. Jiems paduodamas tekstas be skyrybos, todėl jie nebegali pasinaudoti, pavyzdžiui, šauktukais.
- **Apdorojime lieka sutrumpinimų dalių** (`'s`, `'ll`), o tekstas nepaverčiamas mažosiomis raidėmis. TF-IDF raides suvienodina pats.
- **Tik anglų kalba.**

## Galimi patobulinimai

- Daugiau žmonių įvertintų užklausų ir keli vertintojai.
- Kryžminė validacija (*k-fold cross-validation*) vietoj vienos validavimo aibės.
- Modelių parametrų derinimas (`C`, `alpha`).
- Klientų aptarnavimui pritaikytas sentimentų metodas.
- Sentence-BERT kaip pagrindinis vektorizavimas, jei svarbiausias tikslumas, o ne paaiškinamumas.

---

## Vartotojo sąsaja (Streamlit)

[app.py](app.py) – vieno puslapio programa. Vartotojas įveda anglišką užklausą ir paspaudžia **Analyze Ticket**. Programa parodo:
- **Predicted Category** su modelio tikimybe;
- **Urgency** (Low / Medium / High) su modelio tikimybe;
- **Sentiment**: žalia – positive, pilka – neutral, raudona – negative;
- **Recommended Department**, parinktą fiksuota taisykle pagal kategoriją:

| Kategorija | Skyrius |
|---|---|
| billing | Billing & Payments |
| technical | Technical Support |
| account | Account Management |
| feature_request | Product Development |
| other | General Support |

Programa modelių nemoko. Ji įkelia `issaugoti_modeliai/` failus ir naudoja tą patį apdorojimą bei sentimentų metodą kaip notebook'as.

[preprocessing.py](preprocessing.py) funkcijos atitinka notebook'o 13 skyriaus funkcijas. Šešioms testinėms užklausoms sąsaja grąžina tas pačias prognozes ir tikimybes kaip notebook'as.

### Paleidimas

1. Atidarykite terminalą projekto aplanke ir aktyvuokite aplinką:
   ```powershell
   conda activate nlp_vu
   ```
2. Įdiekite bibliotekas ir spaCy anglų kalbos modelį (vieną kartą):
   ```powershell
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```
3. Jei `issaugoti_modeliai/` aplanko nėra, paleiskite visą notebook'ą (**Run All**).
4. Paleiskite sąsają:
   ```powershell
   streamlit run app.py
   ```
5. Naršyklėje atsidarys `http://localhost:8501`. Programą sustabdysite terminale paspaudę **Ctrl+C**.

Sąsajai Sentence-BERT ir torch nereikalingi. Jų reikia tik notebook'o 7 skyriui. Pirmą kartą jį paleidus, Sentence-BERT modelis (~90 MB) atsisiunčiamas iš Hugging Face.
