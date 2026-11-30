# Sejro Labs - Plateforme de scoring de rachat

## Démo locale

Avec Docker démarré, lancer ces deux commandes depuis la racine du dépôt.

```powershell
docker compose up --build --wait
docker compose run --rm registry
```

Ouvrir [Swagger](http://127.0.0.1:8080/docs) pour tester les routes et
[MLflow](http://127.0.0.1:5000) pour retrouver le modèle
`sejro-scoring-olist`, alias `olist-logistic-v1`. Le registre
associe l’artefact JSON au contrat OpenAPI de l’API en cours
d’exécution. La commande vérifie les fichiers téléchargés et
réutilise la version existante si leur contenu est identique.

Avec Python installé, vérifier la prédiction, la reconstruction SHAP
et le rejet d’une entrée invalide, puis mesurer le p95 à chaud sur
la boucle locale.

```powershell
python scripts/verify_local.py --requests 100
```

Arrêter la démo avec `docker compose down`. Le volume nommé conserve
les expériences, les versions et les artefacts MLflow.

## Objectif

Construire une plateforme qui estime, pour chaque client éligible,
la probabilité de réaliser un nouvel achat dans les 90 jours.

L’équipe CRM pourra utiliser le score pour segmenter les clients selon
leur probabilité de rachat et sélectionner une audience pour une campagne.

## Données

Le projet s’appuie sur les données de commandes du jeu de données
Olist Brazilian E-Commerce.

## Livrable

L’API FastAPI expose les probabilités de rachat et les principaux
facteurs qui contribuent à chaque prédiction.
## Validation temporelle Olist

Placer les CSV des commandes, des clients et des articles dans `data/raw`.
Depuis la racine du dépôt, après `poetry install` :

```powershell
poetry run python -m mktscore.models.temporal --observed-through 2018-09-01
```

Chaque ligne représente un client Olist (`customer_unique_id`) à une date
de scoring. Un client devient éligible après sa première livraison.
La récence, la fréquence et le montant cumulé des articles hors livraison
sont calculés sur les commandes déjà passées et livrées à cette date.
L’imputation médiane et la standardisation sont ajustées avec la régression
logistique sur les seules cohortes d’entraînement.

La cible vaut 1 si le client passe une nouvelle commande dans
]date de scoring, date de scoring + 90 jours] et si cette commande est
livrée au plus tard 30 jours après la fin de cette fenêtre. Ce délai fixe
permet de dater la disponibilité des cibles. Il exclut les livraisons
encore en attente à cette échéance, alors que `rfm_target.sql` tient
compte du statut final dans l’extrait. La borne d’observation du
1er septembre est fixée à partir de la couverture de l’extrait Olist.
Le volume d’achats chute de 6 512 en août à 16 en septembre.

| Scoring | Usage | Clients | Rachats |
| --- | --- | ---: | ---: |
| 01/10/2017 | Entraînement | 24 150 | 212 |
| 01/11/2017 | Entraînement | 28 475 | 260 |
| 01/12/2017 | Entraînement | 32 996 | 254 |
| 01/01/2018 | Entraînement | 39 964 | 290 |
| 01/05/2018 | Test | 66 167 | 395 |

Les cibles d’entraînement sont toutes disponibles au 1er mai. Le test
observe les achats jusqu’au 30 juillet et les livraisons jusqu’au 29 août.
Un même client peut apparaître à plusieurs dates, comme lors de campagnes
CRM successives. Ses achats futurs ne contribuent jamais à ses variables
à une date antérieure. Les cohortes d’entraînement ayant des fenêtres
qui se chevauchent, leurs lignes ne sont pas des observations indépendantes.

Avec pandas 3.1.1 et scikit-learn 1.9.1, la PR-AUC, calculée par `average_precision_score`, atteint **0,018250**
pour une prévalence de **0,005970**, soit environ **3,06 fois** la référence
sans classement. Parmi 1 000 contacts, la logistique retrouve **30** futurs
acheteurs (7,59 % de rappel, 3,00 % de précision), la récence en retrouve
**17** (4,30 % de rappel) et le hasard en retrouve **5,97 en moyenne**.
Ces résultats mesurent la qualité du classement à une date. Pour établir
l’effet incrémental d’un contact CRM, il faut comparer une audience
contactée à un groupe témoin aléatoire.

### Comparaison avec XGBoost

```powershell
poetry run python -m mktscore.models.temporal --observed-through 2018-09-01 --early-stopping-date 2018-01-01 --early-training-dates 2017-08-01 2017-09-01
```

Les cohortes d’août et septembre 2017 servent à ajuster un premier modèle.
La cohorte du 1er janvier 2018 sert à sélectionner le nombre d’arbres sur
la métrique `aucpr`, avec une patience de 25 itérations. Toutes ces cibles
sont disponibles au moment où elles sont utilisées. Le modèle final est
réentraîné avec le nombre d’arbres retenu sur les quatre mêmes cohortes
que la logistique. La cohorte de mai sert à évaluer les deux modèles avec
la même average precision et le même budget CRM de 1 000 contacts.

Le poids des positifs est le ratio négatifs/positifs calculé sur chaque
jeu d’entraînement. Il atteint 122,61 au réentraînement final. Cette
pondération augmente la contribution des rachats pendant l’ajustement.
Les scores pondérés nécessitent une évaluation de calibration avant
d’être interprétés comme des probabilités de rachat.

| Modèle | PR-AUC (average precision) | Rachats retrouvés dans le top 1 000 | Rappel |
| --- | ---: | ---: | ---: |
| Logistique | 0,018250 | 30 | 7,59 % |
| XGBoost | 0,011165 | 29 | 7,34 % |
| Récence | | 17 | 4,30 % |

L’arrêt précoce retient un seul arbre. Son nombre limité de scores
distincts rend le top 1 000 sensible au départage des ex æquo, qui suit
l’ordre des identifiants clients. La logistique reste la référence à ce
stade sur cette cohorte et avec ces trois variables.

### Recherche d’hyperparamètres avec Optuna

```powershell
poetry run python -m mktscore.models.trainer --trials 20 --output docs/optuna_olist.json
```

Le premier essai reprend le XGBoost de référence. Les suivants explorent
la profondeur, le taux d’apprentissage, le poids minimal des feuilles
et la pondération des rachats. L’arrêt précoce choisit le nombre d’arbres
avec `aucpr`. Optuna départage ensuite les essais par average precision
sur janvier. Le [rapport JSON](docs/optuna_olist.json) conserve les 20
essais, les versions des bibliothèques et les paramètres finaux.

L’essai retenu atteint 0,02585 d’average precision en janvier, contre
0,01237 pour le premier essai. Sur mai, le XGBoost optimisé atteint
0,01650 et retrouve 32 acheteurs dans le top 1 000 (8,10 % de rappel).
La logistique atteint 0,01825 et retrouve 30 acheteurs (7,59 % de rappel).
Mai avait déjà servi aux comparaisons précédentes. L’écart de deux
acheteurs motive une confirmation sur une nouvelle période avant de
choisir le modèle pour ce budget CRM.

### Calibration isotonique de la logistique

```powershell
poetry run python -m mktscore.models.calibrator --reliability-csv docs/calibration_olist.csv
```

La logistique est entraînée sur août et septembre 2017. Elle reste figée
pendant l’ajustement isotonique sur janvier et l’évaluation sur mai.
Cette expérience compare les probabilités avant et après calibration
pour un même modèle. La logistique de comparaison avec XGBoost utilisait
davantage de cohortes d’entraînement.

| Prédiction sur mai | Score de Brier (plus bas = mieux) | Rachats attendus |
| --- | ---: | ---: |
| Taux constant observé en janvier | 0,005935761 | 480,14 |
| Logistique brute | 0,005931185 | 429,73 |
| Logistique calibrée | 0,005946449 | 455,66 |

Mai compte 395 rachats parmi 66 167 clients. Dans le même top 1 000
défini par le classement brut, on observe 31 rachats, contre 34,44
attendus avec les probabilités brutes et 49,28 après calibration.
Sur cette période, l’isotonique dégrade le Brier et surestime davantage
le volume attendu dans le segment CRM prioritaire.

Le [diagramme de fiabilité](docs/calibration_olist.png) compare, pour
les mêmes déciles de score brut, les probabilités moyennes au taux
de rachat observé. Les points sont disponibles dans le
[CSV de fiabilité](docs/calibration_olist.csv).

### Explications SHAP de la logistique brute

```powershell
poetry run python -m mktscore.models.explainer --output docs/shap_olist.json
```

L’explication reprend le modèle brut de l’expérience de calibration,
ajusté sur août et septembre 2017. Les contributions SHAP
interventionnelles sont calculées exactement pour ce modèle linéaire
dans l’espace des log-odds, après imputation et standardisation.
Pour chaque variable, elles valent son coefficient multiplié par
l’écart à la moyenne transformée du jeu d’entraînement. La valeur de
référence et les contributions reconstruisent les 66 167 log-odds de
mai avec une erreur absolue maximale inférieure à 10⁻¹⁰.
Cette attribution explique la prédiction du modèle et ne répartit pas
le crédit en fonction des corrélations entre les variables RFM.

La récence domine globalement avec une contribution absolue moyenne
de 0,436 log-odds, devant la fréquence (0,058) et le montant (0,017).
Pour le client sélectionné au rang 500, la probabilité brute est de
2,38 %. Ses deux commandes livrées expliquent l’essentiel de la hausse
du score par rapport à la référence (+0,988 log-odds). Son dernier
achat remonte à 59 jours (+0,152) et le montant cumulé des articles
est de 99,80 BRL (−0,006).

Le [graphique](docs/shap_olist.png) présente les deux lectures.
Le [rapport JSON](docs/shap_olist.json) contient les contributions
globales et locales sans identifiant client.

### Uplift publicitaire sur Criteo

Le [notebook Criteo](notebooks/04_uplift_criteo.ipynb) compare les
T-Learner et S-Learner sur la visite, avec l’affectation randomisée
comme traitement. Il contient la procédure pour rejouer le benchmark.
Sur le test, le S-Learner devance le T-Learner sur le Qini et l’AUUC.
Au budget de 20 % fixé pour la lecture CRM, le T-Learner estime
40,76 visites incrémentales par 1 000 utilisateurs ciblés, contre
39,48 pour le S-Learner et 10,75 pour le ciblage aléatoire.
L’écart entre les deux modèles à ce budget reste descriptif.

Données de Criteo AI Lab, v2.1, sous licence CC BY-NC-SA 4.0.
Source et référence bibliographique dans le notebook.

## Contrats de l’API CRM

Les schémas Pydantic 2 se trouvent dans
[`mktscore.api.schemas`](src/mktscore/api/schemas.py). Ils valident les
entrées et les sorties des routes FastAPI.

| Route | Entrée | Réponse |
| --- | --- | --- |
| `GET /health` | Aucune | Statut `ok` et version du modèle chargé |
| `POST /predict` | Variables RFM | Probabilité brute de rachat à 90 jours et version du modèle |
| `POST /explain` | Mêmes variables RFM | Même prédiction, valeur de référence et trois contributions signées en log-odds |

La récence est un entier positif ou nul. La fréquence est un entier
d’au moins 1, puisque la population éligible a déjà reçu une commande.
Le montant des articles est exprimé en BRL hors livraison. Il peut être
omis ou valoir `null` pour laisser le pipeline l’imputer. Une valeur de
0 représente un montant effectivement nul. Les nombres transmis sous
forme de chaînes et les champs inconnus sont rejetés avec un statut HTTP 422.
La récence et la fréquence respectent la plage des entiers exacts en JSON.

Le client au rang 500 de l’analyse SHAP sert d’exemple pour le test
HTTP. Avec le modèle brut entraîné sur août et septembre 2017, ses
variables RFM correspondent à une probabilité d’environ 2,38 %.

```json
{
  "recence_jours": 59,
  "frequence": 2,
  "montant_articles_brl": 99.8
}
```

### Lancer le service en local

```powershell
poetry install
poetry run uvicorn mktscore.api.app:app
```

Le service charge le modèle JSON versionné `olist-logistic-v1` une seule
fois au démarrage. Le fichier embarque les paramètres d’imputation,
de standardisation et de régression, ainsi que la référence SHAP.
Les CSV Olist sont nécessaires pour reproduire l’export.

```powershell
poetry run python -m mktscore.models.export_model --output src/mktscore/models/olist_logistic_v1.json
```

Le [Swagger local](http://127.0.0.1:8000/docs) permet de tester les trois
routes. Pour le cas RFM ci-dessus, `/predict` et `/explain` renvoient
une probabilité brute d’environ 0,023816. Pour reconstruire cette
probabilité depuis l’explication, ajouter les trois contributions à
`reference_log_odds`, puis appliquer la fonction logistique.

### Lancer et tester le service dans Docker

Depuis la racine du dépôt, avec le moteur Linux de Docker démarré :

```powershell
docker build --output type=cacheonly --target test -f docker/Dockerfile .
docker build -f docker/Dockerfile -t sejro-scoring:api .
docker run --rm -p 127.0.0.1:8080:8080 sejro-scoring:api
```

La cible `test` exécute pytest pendant la construction. L’image finale
utilise le groupe de dépendances `serving` verrouillé par Poetry et tourne
avec l’utilisateur non-root d’UID 10001. Le contexte de construction
contient uniquement les fichiers nécessaires au service et aux tests.
Le conteneur écoute sur `PORT`, qui vaut 8080 par défaut, et son contrôle
de santé interroge `/health`.

Une fois le conteneur démarré, ces requêtes peuvent être lancées depuis
un autre terminal PowerShell.

```powershell
$base = 'http://127.0.0.1:8080'
$rfm = @{ recence_jours = 59; frequence = 2; montant_articles_brl = 99.8 } | ConvertTo-Json
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/predict" -Method Post -ContentType 'application/json' -Body $rfm
Invoke-RestMethod "$base/explain" -Method Post -ContentType 'application/json' -Body $rfm
```

### Lancer l’API et MLflow avec Docker Compose

Depuis la racine du dépôt :

```powershell
docker compose up --build --wait
docker compose ps
```

- API et Swagger sur [127.0.0.1:8080/docs](http://127.0.0.1:8080/docs).
- Interface MLflow sur [127.0.0.1:5000](http://127.0.0.1:5000).

Depuis le poste hôte, configure un client MLflow avec
`MLFLOW_TRACKING_URI=http://127.0.0.1:5000`. Depuis un autre conteneur
sur le réseau Compose, l’URI est `http://mlflow:5000`. Si un port hôte
est déjà occupé, définis `SCORING_PORT` ou `MLFLOW_PORT` avant
`docker compose up` et utilise le nouveau port dans l’URL locale.

MLflow conserve dans le volume nommé `mlflow-data` les métadonnées
SQLite des essais et leurs artefacts. `docker compose down` arrête les
services en conservant ce volume. L’API charge son modèle JSON au
démarrage et peut continuer à servir des prédictions pendant un
redémarrage de MLflow.

## CI et audit de dérive

Le workflow [CI](.github/workflows/ci.yml) exécute Ruff, mypy et pytest
avec un seuil de couverture initial de 45 %, branches incluses. Le
[workflow de déploiement](.github/workflows/cd.yml) réutilise ces
vérifications sur `main`. Pour configurer l’identité fédérée et les
variables nécessaires, voir le [guide Google Cloud](docs/deploiement-gcp.md).

L’audit compare deux CSV contenant `recence_jours`, `frequence` et
`montant_articles_brl`. Passer une référence représentative du modèle
et une fenêtre de service préparée avec les mêmes définitions RFM.

```powershell
poetry run python -m mktscore.monitoring.run_audit --reference reference.csv --observed service.csv --output audit.json
```

Le PSI utilise des quantiles de la référence et conserve des classes
distinctes pour les variables à faible cardinalité. Il compte
séparément les valeurs hors des bornes et les valeurs manquantes.
Le lissage évite la division par zéro. Les seuils de surveillance
(0,10) et d’alerte (0,25) servent de repères. Une alerte sur les
entrées invite à examiner la population et les données de collecte,
puis à mesurer la performance quand les cibles arrivent à maturité.

Voir l’[architecture](docs/architecture.md) et l’[exemple Azure Pipelines](docs/azure-pipelines.md).

Dans l’[audit de démonstration Olist](docs/audit_olist.json), la
référence regroupe les cohortes d’août et septembre 2017 utilisées
pour entraîner le modèle. La fenêtre observée correspond à la cohorte
historique de mai 2018. La récence déclenche une alerte (PSI **1,971**).
En mai, **13,0 %** des clients dépassent la récence maximale de la
référence (350 jours). La fréquence (0,001) et le montant (0,004) restent
stables selon ces seuils. Cette comparaison illustre le vieillissement
d’une base éligible entre deux dates. L’audit d’un service utilise
les variables réellement reçues pendant la fenêtre de service.
