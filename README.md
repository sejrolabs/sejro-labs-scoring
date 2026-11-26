# Sejro Labs - Plateforme de scoring de rachat

## Objectif

Construire une plateforme qui estime, pour chaque client éligible,
la probabilité de réaliser un nouvel achat dans les 90 jours.

L’équipe CRM pourra utiliser le score pour segmenter les clients selon
leur probabilité de rachat et sélectionner une audience pour une campagne.

## Données

Le projet s’appuiera sur les données de commandes du jeu de données
Olist Brazilian E-Commerce.

## Livrable

Une API FastAPI exposera les probabilités de rachat et les principaux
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
