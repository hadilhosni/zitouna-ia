# Zitouna IA — assistant agricole en darija

Projet 100 % local : vision, ASR, RAG, génération contrôlée et TTS. Aucune clé API
ou connexion à un fournisseur LLM distant n'est nécessaire.

## Architecture

1. Une image est classifiée par un modèle CNN entraîné localement.
2. La question vocale est transcrite par Whisper local (ou saisie au clavier).
3. La question, la classe prédite et la confiance sont recherchées dans l'index local.
4. Le garde-fou refuse toute réponse lorsque la pertinence est inférieure au seuil.
5. La réponse est générée uniquement à partir des passages retrouvés et cite ses sources.
6. La lecture audio utilise Piper/Coqui local si configuré.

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
  images/
    train/<classe>/
    val/<classe>/
    test/<classe>/
  audio/
models/
```

Le projet ne télécharge pas les données automatiquement. Placez les PDF sous
`data/documents`. Le dataset d'images doit suivre la structure déjà utilisée :
`data/train/<classe>`, `data/val/<classe>` et `data/test/<classe>`.
Le dossier `data/documents` doit contenir au moins un PDF avant de lancer
`src.ingest` ; sinon la commande s'arrête avec `Aucun PDF exploitable`.

## Commandes d'exécution

Exécutez les étapes dans cet ordre après l'installation des dépendances :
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
.\.venv312\Scripts\python.exe -m src.download_whisper --model base --output models/whisper

# 5. Générer les visuels du rapport
.\.venv312\Scripts\python.exe scripts/create_report_visuals.py

# 6. Évaluer les questions RAG
.\.venv312\Scripts\python.exe -m src.evaluate

# 7. Lancer les tests
.\.venv312\Scripts\python.exe -m pytest -q

# 8. Lancer l'application (laisser cette commande ouverte)
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

Whisper est exécuté localement depuis `models/whisper/base.pt`. La commande
`download_whisper` est une étape d'installation unique ; l'application ne
télécharge aucun modèle pendant une requête. Le pipeline lit l'audio en mono
16 kHz, transcrit en arabe et affiche langue, durée, segments, `avg_logprob`,
`no_speech_prob` et une qualité estimée. Le modèle `small` peut améliorer la
derja mais sera plus lent sur CPU.

Les classes vision sont présentées en arabe : `Saglikli` devient « سليم / صحي »,
`Kus_Gozu_Mantari` devient « مرض عين الطاووس » et `Pas_Akari` devient « سوس
الصدأ ». Les questions de taille sont enrichies avec les termes FAO/CIHEAM, et
les questions sur عين الطاووس avec les termes EPPO. Les détails de dosage sont
retirés de la réponse et remplacés par une orientation vers un conseiller.

Le TTS utilise `pyttsx3` et Windows SAPI localement. Installez une voix arabe
dans les paramètres Windows pour obtenir une lecture correcte de la derja ;
sans voix arabe, l'application conserve la réponse écrite et affiche clairement
la raison au lieu d'utiliser un service distant.

## Sécurité

- seuil de confiance CNN configurable ;
- seuil de pertinence RAG configurable ;
- refus hors corpus obligatoire ;
- aucune posologie de pesticide générée ;
- citation de document et page pour chaque réponse ;
- journal JSON des décisions pour l'évaluation et la démonstration.

Voir [REPORT.md](REPORT.md) pour le rapport académique, les limites et le protocole
de validation demandé par le jury.
