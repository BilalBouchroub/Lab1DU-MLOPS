# MLOps Lab 01 — Prédiction du churn client

Ce projet met en place un pipeline MLOps pédagogique de bout en bout autour d’un problème de classification : prédire si un client risque de quitter un service (churn). Il utilise un jeu de données synthétique afin que l’expérience soit reproductible et ne dépende pas de données clients réelles.

## Objectifs du lab

- Générer et contrôler des données de churn.
- Entraîner un modèle scikit-learn avec un prétraitement cohérent des variables numériques et catégorielles.
- Choisir le seuil de décision sur un jeu de validation, puis évaluer le modèle sur un jeu de test séparé.
- Enregistrer les modèles, leurs empreintes et leurs métriques dans un registre local.
- N’activer qu’un candidat qui passe une règle de qualité, et pouvoir revenir à une version acceptée.
- Exposer le modèle via une API FastAPI, journaliser les prédictions et surveiller un éventuel changement des données (drift).

## Architecture

```text
Génération → Préparation → Entraînement → Évaluation → Enregistrement
                                                        ↓
                                      API FastAPI ← Modèle actif
                                           ↓
                                  Logs → Détection de drift
```

Le modèle est une régression logistique. Les colonnes numériques sont standardisées et les colonnes catégorielles encodées avec `OneHotEncoder`. Les données sont réparties en entraînement (60 %), validation (15 %) et test (25 %). Le seuil est choisi sur la validation; le test reste réservé à l’évaluation finale.

## Structure du dépôt

| Chemin | Rôle |
| --- | --- |
| `src/generate_data.py` | Génère `data/raw.csv` de manière reproductible. |
| `src/prepare_data.py` | Nettoie les données et vérifie le schéma et les valeurs manquantes. |
| `src/train.py` | Entraîne un candidat, choisit le seuil et écrit les splits. |
| `src/evaluate.py` | Mesure les performances du candidat sur le jeu de test. |
| `src/register.py` | Vérifie les empreintes et la règle F1 avant d’activer le modèle. |
| `src/api.py` | API FastAPI avec `/health` et `/predict`. |
| `src/monitor_drift.py` | Compare les moyennes des entrées récentes aux statistiques de référence. |
| `src/rollback.py` | Réactive une version précédemment acceptée. |
| `src/pipeline_utils.py` | Chemins, colonnes et fonctions partagés par le pipeline. |
| `data/`, `models/`, `registry/`, `reports/`, `logs/` | Données, artefacts de modèles, registre, métriques et journaux. |

## Installation

Python 3.9 ou une version compatible avec les dépendances du projet est nécessaire. Depuis la racine du dépôt, dans PowerShell :

```powershell
python -m venv venv_mlops
.\venv_mlops\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install dvc numpy pandas scikit-learn joblib fastapi "uvicorn[standard]" pydantic
```

Le dépôt ne contient pas de fichier de dépendances (`requirements.txt`) pour le moment; les commandes ci-dessus installent les bibliothèques utilisées par les scripts.

## Exécuter le pipeline

Lancer les commandes depuis la racine du dépôt, dans cet ordre :

```powershell
python src/generate_data.py
python src/prepare_data.py
python src/train.py --version v1 --seed 42
python src/evaluate.py
python src/register.py
```

Par défaut, `register.py` applique un seuil d’acceptation de F1 à `0.70` et exige aussi que le F1 dépasse la baseline. Si le candidat n’est pas accepté, le modèle actif est conservé.

Pour entraîner une nouvelle version, répéter les étapes d’entraînement, d’évaluation et d’enregistrement avec un autre nom, par exemple `--version v2`.

## Pipeline DVC

Le fichier `dvc.yaml` décrit quatre étapes liées par leurs entrées et sorties :

1. `generate` exécute `src/generate_data.py` et produit `data/raw.csv`. Le jeu synthétique est régénéré avec une graine fixe; aucun téléchargement de dataset ni stockage DVC distant n’est requis.
2. `prepare` nettoie ce CSV et produit `data/processed.csv`.
3. `train` crée les splits train/validation/test, le modèle candidat et ses métadonnées.
4. `evaluate` évalue le candidat sur le test réservé et écrit `reports/metrics.json`, notamment la clé `f1` lue par le Quality Gate de GitHub Actions.

Les scripts et le manifeste `dvc.yaml` sont versionnés dans Git. DVC utilise les dépendances déclarées dans le pipeline pour reconstruire les sorties; les données d’entrée de ce lab sont produites par l’étape `generate` sur le runner, donc aucun accès à un remote DVC n’est nécessaire.

Après installation de DVC et des dépendances Python, valider le pipeline localement depuis la racine avant de pousser un changement destiné à GitHub Actions :

```powershell
dvc dag
dvc repro
python -c "import json; print('f1 =', json.load(open('reports/metrics.json', encoding='utf-8'))['f1'])"
```

Le workflow `.github/workflows/mlops-ci-cd.yml` répète `dvc repro` sur GitHub Actions puis vérifie le F1 de test. Le seuil est configuré par la variable de dépôt `F1_GATE_THRESHOLD`; à défaut, `0.70` est utilisé.

## Démarrer l’API

Après qu’un modèle a été activé par le registre :

```powershell
uvicorn src.api:app --reload
```

- Documentation interactive : <http://127.0.0.1:8000/docs>
- Santé du service : <http://127.0.0.1:8000/health>
- Prédiction : `POST http://127.0.0.1:8000/predict`

Exemple de corps JSON :

```json
{
  "tenure_months": 12,
  "num_complaints": 2,
  "avg_session_minutes": 28.5,
  "plan_type": "basic",
  "region": "EU",
  "request_id": "demo-001"
}
```

Les requêtes de prédiction sont ajoutées à `logs/predictions.log` au format JSON Lines.

## Surveillance et retour arrière

Après quelques prédictions, lancer la vérification de drift :

```powershell
python src/monitor_drift.py
```

Elle examine les dernières requêtes et compare les moyennes des variables numériques aux statistiques de référence. C’est un contrôle simple à visée pédagogique, pas un système complet de monitoring.

Pour revenir à la version acceptée précédente :

```powershell
python src/rollback.py
```

Pour activer une version acceptée précise, fournir son nom de fichier modèle :

```powershell
python src/rollback.py --target churn_model_<run_id>.joblib
```

## Résultats enregistrés dans le dépôt

Les artefacts actuellement présents indiquent que la version active est `v2`. Son évaluation sur 300 exemples de test donne :

| Mesure | Résultat |
| --- | ---: |
| F1 au seuil sélectionné (0,31) | 0,708 |
| F1 de la baseline | 0,696 |
| Précision | 0,574 |
| Rappel | 0,925 |
| Accuracy | 0,593 |

Ces valeurs décrivent les artefacts présents dans le dépôt; elles seront remplacées lors d’une nouvelle exécution du pipeline.

### Vérifications manuelles récentes

Les commandes exécutées dans l’environnement `venv_mlops` ont également permis de vérifier les étapes suivantes :

- **Évaluation** : F1 de `0.7081`, contre `0.6957` pour la baseline.
- **Enregistrement** : le candidat `v2` a passé le gate configuré à `0.70` et a été activé.
- **Rollback** : le retour automatique a restauré `v1` (`churn_model_040aa58936e74eca9116c99cfce5ec31.joblib`), puis l’option `--target` a permis de réactiver `v2` (`churn_model_36a6a96da843473e86aa28a6b1b578f0.joblib`). À la fin de cette vérification, `v2` était le modèle actif.
- **Détection de drift** : sur les 3 prédictions enregistrées, `num_complaints` avait une moyenne de `11`, contre `1.139` à l’entraînement (score Z `8.800`, alerte au seuil `2.5`). Les deux autres variables surveillées n’ont pas déclenché d’alerte : `tenure_months` (score Z `0.136`) et `avg_session_minutes` (score Z `0.126`).

L’alerte de drift est à interpréter avec prudence : elle est calculée sur seulement trois requêtes, ce qui constitue un petit échantillon. L’évaluation, l’entraînement, l’enregistrement et les deux scénarios de rollback ont abouti sans erreur dans cette exécution.

## Notes

- Le dataset est synthétique et convient à un exercice, pas à une décision réelle concernant des clients.
- Les données de test ne servent pas au choix du seuil; celui-ci est calculé sur la validation.
- Le registre est local au dépôt et ne remplace pas un service de suivi de modèles en production.
- Les dossiers `venv_mlops/` et les fichiers de modèle peuvent être volumineux. Un environnement virtuel est normalement recréé localement plutôt que versionné.
