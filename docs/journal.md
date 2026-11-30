## Git et ingénierie Python

J’ai intégré sur `main` le notebook d’analyse exploratoire Olist. Il couvre
la saisonnalité des commandes, les délais de livraison et deux façons de
définir le rachat à 90 jours. En simulant une décision CRM au 1er janvier
2018, j’ai observé 290 rachats parmi 39 964 clients éligibles, soit 0,73 %.

La date de scoring fixe les informations dont l’équipe CRM dispose pour
choisir les clients à contacter. Un délai réel de livraison entre dans les
variables seulement si la livraison a déjà eu lieu. Si aucune commande
du client n’a été livrée à cette date, son délai moyen reste manquant.

Pour évaluer un ciblage limité à 1 000 contacts, je mesurerai la part
des futurs acheteurs retrouvés dans le top 1 000 et la comparerai à une
sélection au hasard. Le rappel du classement par récence reste à mesurer
sur Olist.

En semaine 2, je commence par des fixtures pytest sur des données Olist
synthétiques pour vérifier le chargement et les schémas. Je réutiliserai
cette logique de test pour vérifier les frontières temporelles lors de
la construction des variables RFM et de la cible à 90 jours.

## Semaine 2 · Pytest, BigQuery et A/B testing

Les huit tests d’ingestion Olist couvrent 87,10 % du chargeur, branches
comprises. Ils vérifient notamment les dates, les clés et les articles
orphelins, et simulent un refus d’accès au CSV. Avec le module A/B,
la suite compte douze tests qui passent.

Dans BigQuery, pour la fenêtre de 90 jours étudiée, le partitionnement
par jour d’achat ramène le volume estimé de 776,88 à 165,69 Ko
(−78,7 %), pour les mêmes 21 208 commandes. Le clustering a été étudié
sur le plan conceptuel, sans mesure supplémentaire.

Les requêtes SQL validées dans BigQuery retrouvent 3 345 intervalles
entre commandes, 39 964 clients éligibles au 1er janvier 2018 et
290 clients ayant racheté dans les 90 jours. Le classement par récence
retrouve 13 de ces clients dans le top 1 000, soit 4,48 % de rappel,
contre environ 7,26 clients attendus au hasard. Cette comparaison
repose sur une seule date de scoring.

Le notebook A/B utilise des résultats de campagne simulés. À partir
du taux historique de 0,73 %, détecter une hausse de 0,20 point avec
80 % de puissance et un risque bilatéral de 5 % demande environ
64 268 clients au total. Le notebook illustre aussi le contrôle de
la répartition des groupes (SRM) et la méthode Delta.

En semaine 3, construire des cohortes à plusieurs dates de scoring
avec une fenêtre de suivi complète, puis évaluer une régression
logistique sur une cohorte ultérieure avec la PR-AUC.

## Semaine 3 · Scoring, calibration, SHAP et uplift

La validation Olist suit les achats pendant 90 jours, puis laisse 30 jours
pour confirmer les livraisons. À chaque simulation de campagne, seules
les cohortes dont les cibles sont déjà connues alimentent l’entraînement.
La logistique RFM retrouve 33, 36 et 30 futurs acheteurs dans le top
1 000 de mars, avril et mai 2018, contre 12, 7 et 17 pour la récence.
Les périodes de suivi se chevauchent. Les résultats décrivent la qualité
du ciblage et permettent de comparer les méthodes à budget égal.
[Notebook de validation temporelle](../notebooks/03_validation_temporelle_olist.ipynb).

Sur mai, XGBoost obtient une average precision de 0,01117 avant
optimisation et de 0,01650 après les 20 essais Optuna, contre 0,01825
pour la logistique. Le XGBoost optimisé retrouve 32 futurs acheteurs
dans le top 1 000 contre 30 pour la logistique. Comme mai avait déjà
servi aux comparaisons et que l’écart est de deux acheteurs, la
logistique reste la référence CRM de ce jalon.
[Historique des essais](optuna_olist.json).

Pour la calibration, la logistique a été ajustée sur août et septembre
2017. L’isotonique ajustée sur janvier dégrade le Brier en mai
(de 0,005931 à 0,005946). Dans le même top 1 000, on observe 31 rachats
contre 34,44 attendus avec le score brut et 49,28 après calibration.
Je retiens les probabilités brutes. Les contributions SHAP de cette
logistique reconstruisent les 66 167 scores de mai sur l’échelle des
log-odds. La récence domine en moyenne. Pour le client au rang 500,
la fréquence explique la plus grande part de la hausse du score.
[Diagramme de fiabilité](calibration_olist.png) et [graphique SHAP](shap_olist.png).

Sur Criteo v2.1, l’uplift porte sur la visite après affectation
randomisée. Le S-Learner mène en Qini (0,003114) et en AUUC (0,008998).
À 20 % de l’audience, le T-Learner estime 40,76 visites incrémentales
pour 1 000 personnes ciblées, contre 39,48 pour le S-Learner et 10,75
au hasard. L’écart entre apprenants à ce budget reste descriptif et
ces résultats concernent le benchmark Criteo.
[Notebook uplift](../notebooks/04_uplift_criteo.ipynb).

La semaine 4 débute par les contrats FastAPI de `/health`,
`/predict` et `/explain`. Le contrat de prédiction utilise les
probabilités brutes de la logistique. Les contributions d’explication
s’expriment en log-odds.

## Semaine 4 · FastAPI, Docker et MLflow

L’API sert les probabilités brutes de la logistique Olist avec le
modèle versionné `olist-logistic-v1`. Les contrats Pydantic valident
la récence, le nombre de commandes livrées et le montant des articles.
Un montant absent est imputé à partir de la médiane d’entraînement.
Le service charge les paramètres du modèle et sa référence SHAP au
démarrage. L’export JSON reproduit les probabilités de scikit-learn et
les contributions SHAP pour les 66 167 clients de la cohorte de mai 2018.
[Artefact du modèle](../src/mktscore/models/olist_logistic_v1.json).

Pour le client de référence (59 jours, 2 commandes, 99,80 BRL),
`/predict` et `/explain` renvoient une probabilité de rachat de
2,3816 %. La référence et les contributions SHAP s’additionnent en
log-odds. La fonction logistique restitue le score de `/predict`.
`/health` rapporte la version chargée et une récence négative donne
un HTTP 422.
[Contrats et commandes de vérification](../README.md#contrats-de-lapi-crm).

L’image finale Linux amd64 tourne avec l’UID 10001. Docker mesure
248 Mo pour l’image de service, contre 1,74 Go pour la première
construction avec les bibliothèques d’entraînement. Le groupe
`serving` fournit les dépendances verrouillées de l’API et la cible
Docker de test exécute les 48 tests avec les dépendances de développement.
[Dockerfile](../docker/Dockerfile).

Docker Compose lance l’API et MLflow 3.18.0 sur la boucle locale.
MLflow enregistre les métadonnées dans SQLite et les artefacts dans
le même volume nommé. L’essai de vérification contient le score de
référence et la réponse JSON de l’API. La métrique et le fichier sont
encore lisibles après recréation du conteneur MLflow. L’API a continué
à servir des prédictions pendant l’opération.
[Configuration Compose](../compose.yaml).

La semaine 5 commence par un workflow GitHub Actions pour exécuter
Ruff, mypy et pytest avec un seuil de couverture mesuré sur la suite.

## Semaines 5 et 6 · CI/CD et suivi de dérive

Le workflow de CI vérifie Ruff, mypy et pytest sur les PR. Le seuil
de couverture, branches incluses, est fixé à 45 %, la référence mesurée
avant l’ajout de l’audit. Le workflow Cloud Run utilise la même CI sur
`main`, construit l’image par SHA et déploie son digest depuis
Artifact Registry lorsque la fédération et les variables sont configurées.
[Procédure de déploiement](deploiement-gcp.md).

L’audit PSI fige les classes sur la fenêtre de référence et conserve
les valeurs hors bornes et manquantes. La comparaison historique entre
août–septembre 2017 et mai 2018 déclenche une alerte sur la récence.
En mai, 13,0 % des clients dépassent la borne historique de 350 jours.
La fréquence et le montant restent stables. En service, une alerte
conduit à vérifier la collecte et l’évolution de la population, puis
à comparer les performances quand les rachats sont observables.
[Rapport de démonstration Olist](audit_olist.json).

La validation cloud demande un projet Google Cloud, la fédération
GitHub et un premier déploiement. Les mesures de latence à froid et à
chaud, l’enregistrement dans Vertex AI et l’audit d’une fenêtre de
service réelle restent à réaliser sur cet environnement.

## Livraison locale · v1.0.0

Le jalon livre une plateforme reproductible sur le poste de travail.
Docker Compose démarre FastAPI et MLflow. La commande
`docker compose run --rm registry` associe dans MLflow l’artefact
JSON et le contrat OpenAPI du modèle `olist-logistic-v1`. Une
seconde exécution retrouve la même version et vérifie les deux
fichiers téléchargés.

Le cas Olist de référence renvoie 2,3816 %. Les contributions SHAP
reconstruisent le score et une récence négative renvoie un HTTP 422.
Sur 100 prédictions à chaud depuis le poste Windows avec Docker
Desktop, le p95 mesuré est de 5,8 ms. La suite comprend 57 tests.
[Démo et vérification](../README.md#démo-locale).

Pour la présentation CRM, la logistique retrouve 13 à 29 futurs
acheteurs supplémentaires à budget égal selon la date Olist. Le
notebook Criteo illustre l’effet incrémental d’une affectation
randomisée. L’audit PSI montre comment détecter un changement de
population à examiner avant de recalculer la performance du modèle.

La livraison de référence est locale. La procédure Google Cloud
documente l’extension vers un environnement hébergé.
