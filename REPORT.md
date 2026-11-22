# Rapport académique complet
## Zitouna IA — assistant agricole en darija, vision, ASR local et RAG sécurisé

**Projet :** chatbot agricole multimodal local  
**Public cible :** oléiculteurs tunisiens  
**Matériel de développement :** Intel Core i5-1235U, 24 Go RAM, Intel Iris Xe  
**Principe :** aucune API distante pendant l'utilisation

---

## 1. Introduction

L'oléiculture tunisienne concerne de nombreux agriculteurs qui n'ont pas toujours
un accès immédiat à un conseiller agricole ou à une documentation technique
facile à lire. Le projet propose un assistant vocal capable de comprendre une
question en arabe tunisien, d'analyser une photo de feuille d'olivier et de
chercher une réponse dans des documents agricoles vérifiés.

Le système ne se comporte pas comme un chatbot généraliste. Sa connaissance
acceptable est limitée au corpus documentaire local et au modèle de classification
des feuilles. Lorsqu'une réponse n'est pas suffisamment soutenue par les passages
retrouvés, le système refuse poliment.

L'objectif est donc double :

1. faciliter l'accès au conseil agronomique par la voix et l'image ;
2. empêcher une réponse inventée qui pourrait conduire à une mauvaise pratique.

---

## 2. Problématique

### 2.1 Problème utilisateur

L'utilisateur peut :

- parler en darija plutôt qu'en français ou en arabe standard ;
- avoir des difficultés à lire un manuel agricole ;
- ne pas connaître le nom de la maladie visible sur sa feuille ;
- poser une question courte et ambiguë, par exemple :
  `وقتاش نحشّش زيتوني؟`.

### 2.2 Problème technique

Le projet doit combiner plusieurs tâches :

- reconnaissance automatique de la parole ;
- compréhension d'une question dialectale ;
- classification d'image ;
- recherche multilingue dans des PDF ;
- réponse compréhensible et citée ;
- lecture vocale locale.

### 2.3 Problème de sécurité

Une hallucination dans le domaine agricole est plus grave qu'une simple erreur
conversationnelle. Une réponse incorrecte peut entraîner :

- un traitement inefficace ;
- une perte de récolte ;
- une mauvaise utilisation d'un produit phytosanitaire ;
- un risque pour l'agriculteur, le consommateur ou l'environnement.

La contrainte principale est donc :

> Le système ne doit pas compléter une information absente du corpus.

Les dosages précis de pesticides sont explicitement exclus de la réponse
automatique et renvoient à l'étiquette officielle ou à un conseiller.

---

## 3. Choix du sujet

Le sujet a été choisi parce qu'il réunit un besoin social concret et plusieurs
approches d'intelligence artificielle dans un seul service :

- **vision artificielle** pour reconnaître une maladie ;
- **ASR** pour comprendre la voix en arabe ;
- **NLP/RAG** pour retrouver la connaissance dans les documents ;
- **TTS** pour restituer la réponse vocalement ;
- **système de sécurité** pour contrôler les réponses.

Le choix du fonctionnement local répond à quatre contraintes :

1. préserver les données vocales et les photos ;
2. fonctionner sans abonnement ou clé API ;
3. rendre le système reproductible pour le jury ;
4. conserver le contrôle sur les modèles et les sources.

Le choix est aussi adapté à une démonstration courte : le jury peut parler,
prendre une photo, observer le diagnostic, vérifier la citation et tester un
refus hors corpus.

---

## 4. État de l'art

### 4.1 Classification d'images

Trois approches ont été considérées :

| Approche | Avantages | Limites |
|---|---|---|
| CNN entraîné depuis zéro | contrôle complet | demande beaucoup de données et de calcul |
| Transfer learning ResNet | bon compromis sur petit dataset | dépend du décalage entre dataset et terrain |
| API de vision distante | mise en œuvre rapide | réseau, coût, confidentialité, non-local |

Le projet utilise un ResNet18 entraîné localement. Le modèle reçoit une image
redimensionnée en 224×224 et produit une classe ainsi qu'une confiance.

### 4.2 Reconnaissance vocale

| Approche | Avantages | Limites |
|---|---|---|
| API cloud | qualité et intégration simples | données envoyées, réseau et coût |
| Whisper local | multilingue, reproductible, hors ligne | latence CPU et poids à installer |
| modèle spécialisé derja | potentiel de meilleure précision | dataset vocal annoté difficile à obtenir |

Le projet utilise Whisper `base` local. Le checkpoint est présent dans
`models/whisper/base.pt`. L'application ne télécharge aucun modèle pendant une
requête.

### 4.3 Réponse documentaire

| Approche | Avantages | Risque |
|---|---|---|
| LLM seul | réponse fluide | hallucination et absence de preuve |
| recherche par mots-clés | simple et explicable | faible robustesse aux variantes linguistiques |
| RAG génératif | contexte + reformulation | le LLM peut dépasser le contexte |
| RAG extractif | traçabilité maximale | réponse moins naturelle |

Le socle choisi est un RAG extractif multilingue : embeddings
`paraphrase-multilingual-MiniLM-L12-v2`, index FAISS, passages avec nom du PDF et
page. Une reformulation par LLM local pourra être ajoutée plus tard, mais
uniquement sur les passages validés.

### 4.4 Interface

Une application mobile native offre une bonne expérience mais augmente le temps
de développement. Une PWA est adaptée au téléphone, mais demande une séparation
frontend/backend. Streamlit a été choisi pour le prototype académique : il permet
de démontrer rapidement la photo, la voix, le texte et les résultats.

---

## 5. Étude comparative et justification

### 5.1 Solution retenue

La solution retenue est une architecture en pipeline :

```text
Photo ──> ResNet18 ──> classe + confiance ─┐
                                           ├─> requête enrichie
Voix ──> Whisper local ──> texte + qualité ┘
                     │
                     v
          embeddings multilingues + FAISS
                     │
          seuil de pertinence et filtrage
                     │
          réponse citée ou refus sécurisé
                     │
          TTS local optionnel
```

### 5.2 Pourquoi ne pas utiliser une API ?

Une API pourrait être plus simple, mais elle contredirait le cahier des charges
100 % local. Elle introduirait aussi un risque de confidentialité pour les voix
et les photos, ainsi qu'une dépendance à la connexion et à la disponibilité du
service.

### 5.3 Pourquoi un seuil de pertinence ?

Le modèle d'embeddings retourne un score de similarité. Si le meilleur passage
est inférieur à `min_score = 0.42`, la réponse est :

```text
سامحني، ما لقيتش المعلومة هاذي في قاعدة المراجع.
استاشر مهندس فلاحي.
```

Le seuil ne prouve pas que le diagnostic est médicalement exact ; il garantit
seulement que le système ne répond pas lorsqu'il ne trouve pas de support
documentaire suffisant. Il devra être calibré sur un jeu de questions positives
et négatives après ajout des PDF.

### 5.4 Règles métier

Les noms internes du dataset sont traduits pour l'utilisateur :

- `Saglikli` → **سليم / صحي** ;
- `Kus_Gozu_Mantari` → **مرض عين الطاووس** ;
- `Pas_Akari` → **سوس الصدأ**.

Les intentions spécialisées enrichissent la recherche :

- `وقتاش نحشّش زيتوني؟` → termes de taille FAO/CIHEAM ;
- `كيفاش نعالج عين الطاووس؟` → termes de lutte EPPO ;
- question de dosage → suppression des détails numériques et renvoi au conseiller.

---

## 6. Partie expérimentale

### 6.1 Données vision

Le dataset local est structuré ainsi :

```text
data/
  train/
    Kus_Gozu_Mantari/
    Pas_Akari/
    Saglikli/
  val/
  test/
```

Les volumes observés sont :

| Ensemble | Nombre d'images |
|---|---:|
| Entraînement | 5 011 |
| Validation | 980 |
| Test | 970 |
| Total | 6 961 |

### Visualisation des données

La distribution montre un déséquilibre modéré entre les classes. `Kus_Gozu_Mantari`
est la classe la plus représentée dans l'entraînement, tandis que `Pas_Akari` est
moins représentée. Ce déséquilibre peut contribuer aux confusions observées.

![Distribution des classes](report_visuals/class_distribution.png)

Les exemples ci-dessous montrent la diversité visuelle présente dans le jeu
d'entraînement. Ils ne représentent pas nécessairement les conditions d'une
photo prise sur le terrain.

![Exemples d'images d'entraînement](report_visuals/training_samples.png)

### 6.2 Entraînement vision

Le modèle est un ResNet18 initialisé sans poids distants. Les transformations
comprennent :

- redimensionnement 224×224 ;
- retournement horizontal ;
- rotation aléatoire ;
- normalisation des canaux RGB.

L'optimiseur est AdamW et la fonction de perte est l'entropie croisée. Le
checkpoint conservé est celui ayant la meilleure précision de validation, et non
celui de la dernière époque.

Commande reproductible :

```powershell
.\.venv312\Scripts\Activate.ps1
python -m src.train `
  --data data/train `
  --val-data data/val `
  --output models/olive_cnn.pt `
  --epochs 3 `
  --batch-size 16
```

### 6.3 Résultats vision

Le meilleur modèle a obtenu :

- validation : **77,24 %** ;
- test : **68,76 %** ;
- test : **970 images**.

Matrice de confusion dans l'ordre
`Kus_Gozu_Mantari`, `Pas_Akari`, `Saglikli` :

```text
[[311,  15,  74],
 [ 22, 123, 155],
 [ 19,  18, 233]]
```

Interprétation :

- `Kus_Gozu_Mantari` est relativement bien détecté ;
- `Saglikli` est la classe la mieux reconnue dans le test ;
- `Pas_Akari` est souvent confondu avec `Saglikli` ;
- le résultat est une preuve de concept et non une garantie de diagnostic terrain.

La limite est cohérente avec le décalage possible entre images de dataset et
photos prises dans un verger : éclairage, poussière, arrière-plan et stade de
la maladie.

### 6.4 Graphes d'apprentissage et statistiques

Les courbes suivantes proviennent du journal de la meilleure exécution enregistrée.
La perte de validation augmente à la deuxième époque puis diminue à la troisième,
ce qui justifie la conservation du meilleur checkpoint selon l'accuracy de
validation plutôt que du dernier état du réseau.

![Courbes d'apprentissage](report_visuals/training_curves.png)

La performance globale reste inférieure à la validation, ce qui confirme la
nécessité de tester davantage de photographies terrain.

![Comparaison validation et test](report_visuals/performance.png)

La matrice de confusion permet de distinguer les erreurs par classe et non de
réduire l'analyse à une seule accuracy.

![Matrice de confusion](report_visuals/confusion_matrix.png)

### 6.5 ASR local et analyse de détection

Whisper `base` est stocké localement. Le pipeline :

1. lit l'audio WAV ;
2. convertit en mono 16 kHz ;
3. exécute Whisper sur CPU avec `language="ar"` ;
4. récupère la transcription et les segments ;
5. calcule `avg_logprob` et `no_speech_prob` ;
6. classe la qualité en `good`, `medium` ou `low`.

Un test de silence a montré qu'un modèle ASR peut produire une phrase plausible
sur un audio vide. Le système classe alors la sortie `low` et la bloque avant la
recherche. Cette étape est essentielle pour éviter qu'une hallucination ASR
devienne une réponse agronomique.

Le texte écrit manuellement est prioritaire sur un ancien enregistrement audio.
Whisper n'est appelé que lorsque le champ texte est vide.

### 6.6 RAG

Les PDF sont extraits page par page, découpés en passages, puis encodés avec
`paraphrase-multilingual-MiniLM-L12-v2`. Les vecteurs sont stockés dans FAISS
lorsque sa DLL native est disponible ; sinon, le projet utilise automatiquement
un index NumPy local. Dans les deux cas, le nom du document et le numéro de page
sont conservés. La réponse contient les passages retenus et leurs citations.

**État mesuré au moment de ce rapport :** 10 PDF sont maintenant présents dans
`data/documents`. L'index contient 667 passages dans `passages.json` et
`vectors.npy` (le repli NumPy est utilisé lorsque la DLL FAISS est bloquée par
la stratégie Windows).

Pour compléter et vérifier le RAG :

```powershell
# Depuis la racine du projet, après avoir placé au moins un PDF directement
# dans data/documents (les sous-dossiers ne sont pas parcourus).
Get-ChildItem data/documents -Filter *.pdf
.\.venv312\Scripts\python.exe -m src.ingest --documents data/documents --index data/index
Get-ChildItem data/index
.\.venv312\Scripts\python.exe -m src.evaluate
```

L'indexation doit produire `passages.json` et `vectors.npy`, ainsi que
`index.faiss` si FAISS est utilisable. L'évaluation doit retrouver les deux
questions agricoles (`in-01`, `in-02`) et refuser les deux questions hors corpus
(`out-01`, `out-02`). Il faut relancer l'indexation après chaque ajout ou
modification d'un PDF.

**Résultat mesuré avec ces documents :** `in-01` et `in-02` sont correctement
acceptées, et `out-02` est correctement refusée. `out-01` obtient toutefois un
score de `0.503`, supérieur au seuil `0.42`, et n'est donc pas refusée. Cette
limite montre que la recherche sémantique seule peut trouver une similarité
avec un sujet hors domaine ; il ne faut pas présenter le RAG comme totalement
validé tant que ce cas de refus n'est pas corrigé.

Exemples de questions à poser
Taille et entretien
وقتاش نقصّ الزيتون؟
شنوة الوقت المناسب لتقليم الزيتون؟
كيفاش نعمل تقليم للزيتونة؟
شنوة فوائد التقليم؟
Quand faut-il tailler l’olivier ?
Quels sont les facteurs importants pour la taille de l’olivier ?
كيفاش نعرف مرض عين الطاووس؟
كيفاش نعرف مرض عين الطاووس؟
شنوة أسباب مرض عين الطاووس؟
كيفاش نكافح عين الطاووس؟
Comment reconnaître la maladie de l’œil de paon ?
Quels sont les symptômes du Cycloconium de l’olivier ?
قدّاش يلزم الزيتون ماء؟
كيفاش نروي الزيتون؟
شنوة تأثير الري على الزيتونة؟
شنوة تأثير الري على الزيتونة؟
شنوة العناصر الغذائية اللي يحتاجها الزيتون؟
كيفاش نعرف نقص الحديد عند الزيتون؟
شنوة دور البورون والزنك للزيتون؟
Quels oligoéléments sont importants pour l’olivier ?
شنوة الأمراض اللي تصيب الزيتون؟
علاش أوراق الزيتونة تصفر؟
كيفاش نميّز بين مرض فطري ونقص غذائي؟
Quelles sont les principales maladies de l’olivier ?

### 6.7 TTS local

Le service utilise `pyttsx3` et Windows SAPI localement. Une voix arabe Windows
est nécessaire pour une bonne prononciation. Si elle n'est pas installée,
l'application conserve la réponse écrite et signale clairement la limitation ;
elle ne bascule pas vers une API distante.

### 6.8 Tests logiciels

Les tests couvrent :

- refus sous le seuil de pertinence ;
- citation d'un passage accepté ;
- suppression des dosages ;
- détection de la qualité ASR ;
- priorité du domaine métier ;
- détection des intentions taille et œil de paon ;
- traduction des classes en arabe.

Résultat observé :

```text
8 tests réussis
Syntax validation passed
```

---

## 7. Conclusion et perspectives

### 7.1 Conclusion

Le projet fournit une preuve de concept cohérente d'un assistant oléicole local.
Il combine une vision entraînée sur les données disponibles, Whisper local pour
la voix, un RAG multilingue contrôlé et des règles explicites de sécurité.

La contribution principale n'est pas seulement de produire une réponse, mais de
savoir quand ne pas répondre. Les citations, le seuil, le filtrage des dosages
et l'analyse de qualité audio rendent le comportement plus défendable devant un
jury.

### 7.2 Limites

- le corpus PDF n'est pas encore présent dans `data/documents` ;
- la précision vision de 68,76 % ne suffit pas pour un diagnostic terrain ;
- Whisper `base` est lent sur CPU et n'est pas fine-tuné spécifiquement sur la
  derja tunisienne ;
- la voix arabe Windows n'est pas installée sur la machine testée ;
- la latence complète voix + vision + recherche doit encore être benchmarkée ;
- la qualité agronomique doit être validée par un spécialiste.

### 7.3 Perspectives

1. Ajouter et documenter les PDF FAO, EPPO et CIHEAM.
2. Calibrer `min_score` sur des questions dans et hors corpus.
3. Ajouter des photos terrain tunisiennes et mesurer le macro-F1.
4. Collecter cinq à vingt questions vocales derja annotées par des locuteurs.
5. Comparer Whisper `base` et `small` sur la précision et la latence.
6. Installer une voix arabe locale et mesurer la compréhension audio.
7. Ajouter un LLM local uniquement pour reformuler les passages validés.
8. Déployer l'interface sous forme de PWA après validation du prototype.

---

## 8. Références

1. PlantVillage Dataset, dépôt GitHub open source pour les images de maladies
   végétales.
2. OpenAI Whisper, modèle open source de reconnaissance vocale multilingue.
3. FAO, ressources et manuels de production oléicole.
4. EPPO Global Database, fiches de maladies et ravageurs.
5. CIHEAM-IAMB Bari, publications agricoles méditerranéennes.
6. Sentence Transformers, modèle multilingue pour les embeddings.
7. FAISS, bibliothèque de recherche vectorielle locale.
8. PyTorch et TorchVision, entraînement et inférence du CNN.
9. Streamlit, interface de démonstration.
10. Windows SAPI via `pyttsx3`, synthèse vocale locale optionnelle.

Les liens, licences, dates de téléchargement et fichiers exacts des PDF doivent
être ajoutés dans un registre de sources avant la soutenance finale.
