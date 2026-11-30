# Déploiement Google Cloud

La procédure s’exécute dans Cloud Shell, avec un projet de laboratoire
associé à un compte de facturation et un compte autorisé à créer les
identités, le dépôt Artifact Registry et la fédération. Les identifiants
Google Cloud sont propres au projet choisi.

## Préparer le projet

Utiliser des noms disponibles dans le projet. Adapter la région si besoin.

```bash
export PROJECT_ID="<id-du-projet-google-cloud>"
export REGION="europe-west1"
export ARTIFACT_REPOSITORY="scoring"
export SERVICE="sejro-scoring"
export POOL="github-actions"
export PROVIDER="scoring-main"
export DEPLOY_IDENTITY="scoring-deploy@${PROJECT_ID}.iam.gserviceaccount.com"
export RUN_IDENTITY="scoring-runtime@${PROJECT_ID}.iam.gserviceaccount.com"
export GITHUB_REPO="sejrolabs/sejro-labs-scoring"

gcloud services enable iam.googleapis.com iamcredentials.googleapis.com \
  sts.googleapis.com artifactregistry.googleapis.com run.googleapis.com \
  --project "$PROJECT_ID"
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
gcloud artifacts repositories create "$ARTIFACT_REPOSITORY" \
  --project "$PROJECT_ID" --location "$REGION" --repository-format docker
gcloud iam service-accounts create scoring-deploy --project "$PROJECT_ID"
gcloud iam service-accounts create scoring-runtime --project "$PROJECT_ID"
```

Créer un pool dédié. Le fournisseur accepte uniquement le dépôt désigné,
les événements `push` sur `main` et le workflow de déploiement de ce dépôt.
Les identifiants numériques du dépôt et du propriétaire restent stables
en cas de réutilisation d’un nom GitHub. [Documentation WIF pour GitHub Actions](https://docs.cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines).

```bash
repo_json="$(curl -fsS "https://api.github.com/repos/$GITHUB_REPO")"
repo_id="$(jq -er '.id' <<< "$repo_json")"
owner_id="$(jq -er '.owner.id' <<< "$repo_json")"
gcloud iam workload-identity-pools create "$POOL" --project "$PROJECT_ID" --location global
gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" \
  --project "$PROJECT_ID" --location global --workload-identity-pool "$POOL" \
  --issuer-uri="https://token.actions.githubusercontent.com" \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository_id=assertion.repository_id" \
  --attribute-condition="assertion.repository_owner_id == '${owner_id}' && assertion.repository_id == '${repo_id}' && assertion.ref == 'refs/heads/main' && assertion.event_name == 'push' && assertion.workflow_ref == '${GITHUB_REPO}/.github/workflows/cd.yml@refs/heads/main'"

gcloud iam service-accounts add-iam-policy-binding "$DEPLOY_IDENTITY" \
  --project "$PROJECT_ID" --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository_id/${repo_id}"
gcloud artifacts repositories add-iam-policy-binding "$ARTIFACT_REPOSITORY" \
  --project "$PROJECT_ID" --location "$REGION" --role roles/artifactregistry.writer \
  --member "serviceAccount:$DEPLOY_IDENTITY"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --role roles/run.developer --member "serviceAccount:$DEPLOY_IDENTITY"
gcloud iam service-accounts add-iam-policy-binding "$RUN_IDENTITY" \
  --project "$PROJECT_ID" --role roles/iam.serviceAccountUser --member "serviceAccount:$DEPLOY_IDENTITY"

printf '%s\n' "projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/providers/${PROVIDER}"
```

Définir ces variables dans **Settings → Secrets and variables →
Actions → Variables** du dépôt GitHub.

| Variable | Valeur |
| --- | --- |
| `GCP_PROJECT` | `PROJECT_ID` |
| `GCP_REGION` | `REGION` |
| `GCP_ARTIFACT_REPOSITORY` | `ARTIFACT_REPOSITORY` |
| `GCP_RUN_SERVICE` | `SERVICE` |
| `GCP_RUN_IDENTITY` | `RUN_IDENTITY` |
| `GCP_DEPLOY_IDENTITY` | `DEPLOY_IDENTITY` |
| `GCP_WIF_PROVIDER` | Nom complet du fournisseur affiché ci-dessus |

Configurer `GCP_WIF_PROVIDER` après les autres variables. Elle active le
job de déploiement sur le prochain push vers `main`, après la CI. Le
workflow s’authentifie par OIDC avant de publier l’image. À la création,
Cloud Run applique son contrôle IAM par défaut. Utiliser un nom de
service dédié et accorder `roles/run.invoker` au seul compte qui doit
appeler l’API. [Contrôle IAM Cloud Run](https://docs.cloud.google.com/run/docs/authenticating/public).

## Vérifier le service et mesurer la latence

Après le premier déploiement, vérifier la révision, le digest déployé
et les paramètres d’autoscaling. Le service est configuré avec zéro
instance minimale et deux au maximum. [Déploiement et limites Cloud Run](https://docs.cloud.google.com/run/docs/deploying).

```bash
gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION"
gcloud run services logs read "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --limit 30
url="$(gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --format='value(status.url)')"
python scripts/measure_cloud_run.py "$url" --requests 50
```

Le script mesure un premier appel, puis le p95 des appels suivants
sur la même connexion. Pour attribuer un premier appel au démarrage
à froid, vérifier dans Cloud Logging qu’une nouvelle instance a démarré
au même moment. Publier séparément les mesures à froid et à chaud,
avec le nombre de mesures, la région et la version du modèle. La
latence mesurée depuis Cloud Shell inclut le trajet réseau.

## Préparer une version dans Vertex AI

Utiliser le digest validé dans Artifact Registry. Conserver dans un
préfixe Cloud Storage versionné l’artefact JSON et les schémas générés
par `ScoringRequest.model_json_schema()` et
`PredictionResponse.model_json_schema()`. Référencer ce préfixe et
le digest depuis la version du registre. Activer `aiplatform.googleapis.com`
dans le projet avant l’enregistrement.

```bash
gcloud ai models upload --project "$PROJECT_ID" --region "$REGION" \
  --display-name "sejro-scoring-olist" --model-id "sejro-scoring-olist" \
  --container-image-uri "$IMAGE_DIGEST" --artifact-uri "$VERSIONED_GCS_URI" \
  --container-ports 8080 --container-health-route /health --container-predict-route /predict \
  --version-aliases olist-logistic-v1
```

Pour une version ultérieure, utiliser `--parent-model` avec l’identifiant
du modèle existant et un nouvel alias, à la place de `--model-id`.
Le contrat HTTP du conteneur accepte un objet RFM. Un endpoint Vertex AI
peut transmettre cet objet via `rawPredict`. Un job batch Vertex exige
un adaptateur acceptant son enveloppe `instances`. Pour un premier
audit batch local, préparer des CSV RFM et utiliser `run_audit`.
[Commande d’enregistrement](https://docs.cloud.google.com/sdk/gcloud/reference/ai/models/upload).
