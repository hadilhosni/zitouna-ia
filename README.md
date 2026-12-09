# Zitouna IA — assistant agricole en darija

Projet conçu pour une exécution locale : vision, ASR, RAG et traduction. Aucune
clé API ou connexion à un fournisseur distant n'est nécessaire pendant l'utilisation.
Les modèles doivent être téléchargés une fois au préalable.

## Architecture

1. Une image est classifiée par un modèle CNN entraîné localement.
2. La question vocale est enregistrée dans le navigateur, convertie localement en
   WAV mono 16 kHz, puis transcrite par Whisper local (ou saisie au clavier).
3. La question en derja est traduite localement en français, puis recherchée avec la
   question originale dans un index hybride local (similarité multilingue et termes).
4. Le garde-fou refuse une réponse sans preuve pertinente ou sans lien établi avec l'olivier.
5. Seuls les courts passages retrouvés sont traduits en derja ; leurs sources et pages
   restent affichées. Aucune réponse pré-écrite ne peut s'appliquer au mauvais sujet.
6. Un module TTS Windows local est disponible, mais la lecture audio n'est pas
   encore intégrée à l'interface.

Le mode extractif reste fonctionnel sans LLM local : il assemble les passages cités
et ne complète jamais avec des connaissances externes.

## Installation Windows

Depuis PowerShell, exécutez les commandes depuis la racine du projet. Les commandes
ci-dessous utilisent explicitement l'environnement `.venv312` : il ne faut pas
activer l'ancien environnement `.venv`, qui peut être incomplet.

```powershell
if (!(Test-Path .venv312\Scripts\python.exe)) {
    py -3.12 -m venv .venv312
}

.\.venv312\Scripts\python.exe -m pip install --upgrade pip
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
```

Cette méthode évite les erreurs liées à l'environnement actif, à `pip.exe` bloqué
par la stratégie Windows et aux paquets installés dans un autre Python.
Si Windows bloque la DLL native de FAISS, l'indexation utilise automatiquement
un index NumPy local ; aucune modification supplémentaire n'est nécessaire.

Le matériel fourni (i5-1235U, 24 Go RAM, Intel Iris Xe) est adapté à l'indexation,
à l'inférence CNN CPU et à Whisper `base`/`small`. Un entraînement complet et un
LLM local seront lents sans GPU dédié.

## Données locales

```text
data/
  documents/       # PDF téléchargés manuellement depuis FAO, EPPO, CIHEAM, etc.
  train/<classe>/  # images d'entraînement
  val/<classe>/    # images de validation
  test/<classe>/   # images de test
  audio/
models/
```

Le projet ne télécharge pas les données automatiquement. Placez les PDF sous
`data/documents`. Le dataset d'images doit suivre cette structure :
`data/train/<classe>`, `data/val/<classe>` et `data/test/<classe>`.
Le dossier `data/documents` doit contenir au moins un PDF avant de lancer
`src.ingest` ; sinon la commande s'arrête avec `Aucun PDF exploitable`.
Si Poppler (`pdftotext`) est dans le `PATH`, l'indexeur l'utilise en mode layout,
qui préserve mieux l'ordre de lecture des PDF arabes. Sans Poppler, il garde
l'extraction de repli par `pypdf`.

## Commandes d'exécution

Téléchargez une fois le modèle de traduction local. Ce téléchargement nécessite
Internet et environ 2,3 Go d'espace ; ensuite, les questions et réponses sont
traduites sur le CPU, sans transmettre le texte à un service distant. Les poids
sont ignorés par Git.

```powershell
.\.venv312\Scripts\python.exe -m src.download_translator
```

Le modèle NLLB-200 distilled 600M est distribué sous licence CC-BY-NC-4.0 et
est un modèle de recherche, pas un traducteur spécialisé en agronomie. La derja
et les termes techniques peuvent être mal traduits : les citations sont conservées,
et les conseils de traitement ou de dosage doivent être confirmés par un ingénieur
agricole.

Il n'y a pas de liste fermée de questions : demandez en derja ce qui concerne
l'olivier ou l'huile d'olive, avec vos propres mots. Par exemple : maladies ou
ravageurs, symptômes, irrigation, taille, fertilisation, plantation, récolte,
qualité ou conservation de l'huile. La réponse dépend des informations présentes
dans les PDF locaux ; si une formulation est vague, le système cherche la question
la plus proche, mais peut demander des précisions plutôt que d'inventer.

Exécutez les autres étapes après l'installation des dépendances :
les étapes RAG (1, 6 et 8) nécessitent un index construit à partir d'au moins
un PDF.

```powershell
# 1. Construire l'index RAG à partir des PDF locaux
.\.venv312\Scripts\python.exe -m src.ingest --documents data/documents --index data/index

# 2. Entraîner le modèle vision (facultatif si models/olive_cnn.pt existe déjà)
.\.venv312\Scripts\python.exe -m src.train --data data/train --val-data data/val --output models/olive_cnn.pt --epochs 3

# 3. Évaluer le modèle vision
.\.venv312\Scripts\python.exe -m src.evaluate_vision --data data/test --model models/olive_cnn.pt

# 4. Télécharger une seule fois le modèle Whisper local
.\.venv312\Scripts\python.exe -m src.download_whisper --model small --output models/whisper

# 5. Générer les visuels du rapport
.\.venv312\Scripts\python.exe scripts/create_report_visuals.py

# 6. Générer la figure de classification CNN (projection PCA 2D)
.\.venv312\Scripts\python.exe -m src.classification_figure

# 7. Évaluer les questions RAG
.\.venv312\Scripts\python.exe -m src.evaluate

# 8. Lancer les tests
.\.venv312\Scripts\python.exe -m pytest -q

# 9. Lancer l'application (laisser cette commande ouverte)
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

Relancez l'étape 1 après toute modification des PDF ou de la logique de découpage afin
que l'index contienne les nouveaux passages courts.

Whisper est exécuté localement depuis `models/whisper/small.pt`. La commande
`download_whisper` est une étape d'installation unique ; l'application ne
télécharge aucun modèle pendant une requête. Le pipeline lit l'audio en mono 16 kHz, transcrit en arabe et calcule une qualité
estimée à partir de `avg_logprob` et `no_speech_prob`. L'interface bloque les
transcriptions jugées trop faibles. Le modèle `small` peut améliorer la derja,
mais sera plus lent sur CPU.

Les classes vision sont présentées en arabe : `Saglikli` devient « سليم / صحي »,
`Kus_Gozu_Mantari` devient « مرض عين الطاووس » et `Pas_Akari` devient « سوس
الصدأ ». Les questions de taille sont enrichies avec les termes FAO/CIHEAM, et
les questions sur عين الطاووس avec les termes EPPO. Les détails de dosage sont
retirés de la réponse et remplacés par une orientation vers un conseiller.

Le helper optionnel `src.tts` utilise `pyttsx3` et Windows SAPI localement.
Il n'est pas encore appelé par l'interface. Pour l'utiliser, installez une voix
arabe dans les paramètres Windows.

## Sécurité

- seuil de confiance CNN configurable ;
- seuil de pertinence RAG configurable ;
- refus hors corpus obligatoire ;
- aucune posologie de pesticide générée ;
- citation de document et page pour chaque réponse ;
- journal JSON des décisions pour l'évaluation et la démonstration.

Les cas d'évaluation RAG sont dans `evaluation/questions.json` et les derniers
résultats de vision dans `evaluation/vision_results.json`.
