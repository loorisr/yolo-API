# Revue de code n° 2 — bugs et améliorations

Date : 2026-12-12 · Commit relu : `a227aa2` (branche `main`)

Cette revue fait suite à `REVIEW.md`. Elle reprend les points de la section 2
de cette première revue qui sont toujours ouverts et ajoute les nouveaux
constats. Elle décrit l'état du commit relu ; les correctifs appliqués ensuite
sont listés en §5.

**Vérification :** `go vet ./...` est propre et `go test -race ./...` passe.
Le test d'intégration `TestORTDetectBus` a été **sauté** en local, car
`ORT_LIB_PATH` et `MODEL_PATH` n'étaient pas définis. Les constats ci-dessous
viennent donc de la lecture du code et du binding ONNX Runtime, pas de mesures.

Priorités : **P1** = à corriger, **P2** = utile, **P3** = mineur.

---

## 1. Bugs

### 1.1 [P1] Un échec au démarrage laisse le conteneur « sain » sans jamais réessayer

`cmd/server/main.go:55-63`

Le chargement du modèle se fait en une seule tentative. Si `ensureModel` ou
`detector.New` échoue, la goroutine loggue l'erreur et s'arrête. C'est le cas
par exemple pour une coupure réseau pendant le téléchargement `MODEL_URL`, un
DNS pas encore prêt au boot du NVR ou une bibliothèque ORT absente. Ensuite :

- `/ready` répond 503 pour toujours ;
- le `HEALTHCHECK` (`Dockerfile:39-40`) interroge `/health`, qui reste à 200 ;
- `restart: unless-stopped` ne se déclenche donc jamais.

Le service reste hors d'usage jusqu'à une intervention manuelle, alors qu'une
simple nouvelle tentative aurait suffi. Ce point était déjà signalé en 2.1
dans `REVIEW.md`. L'absence totale de nouvelle tentative l'aggrave : une erreur
passagère devient une panne durable.

**Correction proposée :**

1. Réessayer `ensureModel` avec un backoff exponentiel plafonné, par exemple
   de 2 s à 60 s. Garder l'échec définitif pour les erreurs qui ne changeront
   pas, comme un fichier ORT absent ou une forme de sortie invalide.
2. Après N échecs, ou dès la première erreur définitive, quitter avec un code
   non nul (`os.Exit(1)`) pour que Docker redémarre le conteneur.
3. Faire pointer le `HEALTHCHECK` sur `/ready` avec un `start-period` adapté au
   téléchargement, par exemple 120 s.

### 1.2 [P2] Les réglages Docker par défaut annulent le dimensionnement automatique du pool

`Dockerfile:34-35`, `docker-compose.yml:16-17`

La revue précédente a rendu `POOL_SIZE=0` et `INTRA_THREADS=0` sensibles à la
limite CPU du conteneur (`GOMAXPROCS`). Or l'image et le compose fixent
`INTRA_THREADS=4` et `POOL_SIZE=1` en dur, donc ce calcul n'est jamais utilisé
dans le déploiement réel :

- avec `--cpus 2` ou sur un hôte à 2 cœurs, 4 threads ORT se partagent
  2 CPU : il y a sur-souscription et la latence augmente ;
- sur un hôte à 16 cœurs, seuls 4 cœurs servent et les requêtes s'alignent
  derrière une seule session.

**Correction proposée :** mettre `0` (auto) par défaut dans le Dockerfile et
le compose, et documenter les valeurs explicites comme des surcharges.

### 1.3 [P2] Arrêt sous charge : code de sortie 1 et `/ready` reste à 200

`cmd/server/main.go:105-128`

- `httpSrv.Shutdown` attend au plus 10 s. Une requête en file peut pourtant
  attendre une session jusqu'à 30 s (`poolWaitTimeout`), plus la durée de
  l'inférence. Sous charge, `Shutdown` expire, `run()` renvoie l'erreur et
  `main` affiche `fatal:` puis quitte avec le code 1 lors d'un `docker stop`
  tout à fait normal.
- Rien ne passe `ready` à `false` au moment du SIGTERM. Un orchestrateur ou un
  load balancer continue d'envoyer des requêtes pendant le drain.
- `stop()` (le `NotifyContext`) n'est appelé qu'au retour de `run()`. Un second
  Ctrl-C ne force donc pas l'arrêt immédiat.

**Correction proposée :**

1. Au signal, appeler `srv.MarkUnready()` (à créer) et `stop()`.
2. Ajouter au détecteur un mode « drain », distinct de `Close`, qui fait
   échouer tout de suite les requêtes encore en attente d'une session (503)
   sans toucher aux sessions en cours.
3. Traiter l'expiration de `Shutdown` comme un avertissement et non comme une
   erreur fatale.

### 1.4 [P2] Modèles e2e personnalisés : classes perdues sans avertissement

`internal/detector/detector.go:237-244`, `:381-383`

Pour un modèle e2e, `numClasses` est fixé à 80 (COCO) sans aucune
vérification. Avec un export e2e entraîné sur d'autres classes :

- les détections dont `class_id >= 80` sont supprimées sans aucun log ;
- les autres reçoivent un libellé COCO faux, sans l'avertissement qu'affiche
  le chemin raw (`:264-266`).

Le filtre `?classes=` n'accepte aussi que des noms COCO (`yolo.NameToID`).

**Correction proposée :**

- Court terme : logguer un avertissement unique la première fois qu'un
  `class_id` sort de la table des libellés.
- Moyen terme : charger les libellés depuis un fichier, par exemple une
  variable `LABELS_PATH` ou un `<modèle>.names` à côté du `.onnx`. Le binding
  purego n'expose pas les métadonnées ONNX : on ne peut pas lire la clé
  `names` des exports Ultralytics sans l'étendre.

### 1.5 [P3] Détection du layout encore ambiguë pour les petits `IMG_SIZE`

`internal/detector/detector.go:237`

Un export raw transposé à 2 classes a la forme `(1, A, 6)`. Il est pris pour
un e2e `(1, N, 6)` dès que `A <= 4096` : par exemple `IMG_SIZE=320` donne
2100 ancres. À 640 (8400 ancres), le serveur refuse le modèle au lieu de le
mal interpréter, ce qui est préférable. Ce point était déjà signalé en 2.6.

**Piste :** les exports e2e Ultralytics ont `N = 300` (ou `max_det`), tandis
que le nombre d'ancres est toujours `(s/8)² + (s/16)² + (s/32)²`. Comparer
`d1` à cette formule lève l'ambiguïté.

### 1.6 [P3] Petites imprécisions

- **Coupure à 300 avant le tri.** `detector.go:402-406` arrête la boucle à
  `maxDetections` et ne trie qu'ensuite. Si une sortie e2e n'était pas triée
  par score, on garderait les 300 premières et non les 300 meilleures. Trier
  d'abord, ou tronquer après le tri, rend le code robuste.
- **Panique d'abandon avalée.** Le middleware `recover`
  (`server.go:146-155`) capture aussi `http.ErrAbortHandler`. Il faudrait la
  relancer (`panic(rec)`), comme le fait la bibliothèque standard.
- **`statusRecorder` sans `Unwrap()`.** Le wrapper (`server.go:122-144`) masque
  le `ResponseWriter` d'origine à `http.ResponseController`, par exemple pour
  `SetWriteDeadline` ou `Flush`. Ajouter
  `func (r *statusRecorder) Unwrap() http.ResponseWriter`.
- **Commentaire faux dans `scripts/export-onnx.py:13`.** Il indique
  `MODEL_PATH=/models/yolo26n.onnx` alors que le fichier produit est
  `yolo26n-e2e.onnx`.

---

## 2. Améliorations

### 2.1 [P1] Délester la charge et borner le nombre de requêtes en cours

Point toujours ouvert (2.2 de `REVIEW.md`), précisé ici :

- Le sémaphore `decodeSem` (`handlers.go:319-324`) ne protège que
  `image.Decode`. Il est libéré **avant** le letterbox, qui s'exécute dans
  `Detect` sans aucune borne. L'image décodée, jusqu'à 64 Mio (128 Mio pour un
  PNG 16 bits), reste donc en mémoire en dehors de toute limite.
- Chaque requête en file garde son corps brut (≤ `MAX_BODY_MB`) puis son
  tenseur d'environ 4,7 Mio, sans plafond sur le nombre de requêtes.
- L'attente de `decodeSem` n'a pas de délai maximal.

**Proposition :**

1. Ajouter un sémaphore global de requêtes en cours, par exemple
   `POOL_SIZE × 4`, pris au tout début de `handleDetect` sans attente. S'il
   est plein, répondre tout de suite `503` avec `Retry-After`. La mémoire
   devient alors strictement bornée.
2. Garder `decodeSem` jusqu'à la fin du letterbox, en sortant `letterbox` de
   `Detect` ou en passant un callback, pour que l'image décodée ne vive
   qu'à l'intérieur de la section bornée.

### 2.2 [P2] Moins d'allocations par requête

`internal/detector/detector.go:450-495`

Chaque requête alloue une image RGBA intermédiaire (`nw×nh×4`, environ
1,2 Mio) et un tenseur `[]float32` de 4,7 Mio. Sous charge, cela sollicite
beaucoup le GC.

- Réutiliser les tenseurs d'entrée et les tampons RGBA avec un `sync.Pool`.
  Le tenseur doit rester vivant jusqu'à la fin de `Run`, ce qui est déjà
  garanti par `runtime.KeepAlive`.
- Définir `GOMEMLIMIT` dans l'image, ou le calculer depuis la limite cgroup,
  pour que le GC de Go réagisse avant l'OOM-killer quand le conteneur a une
  limite mémoire.

### 2.3 [P2] L'inférence n'est pas interrompue quand le client se déconnecte

`Session.Run` du binding purego ignore son `ctx`, et le code ne passe pas de
`RunOptions` avec `SetTerminate`. `API.md:307` le documente déjà. Sous charge,
une requête abandonnée occupe quand même une session jusqu'au bout. Deux
options : proposer un correctif en amont du binding (`RunOptions` +
`RunOptionsSetTerminate` déclenché par `ctx.Done()`), ou au minimum vérifier
`ctx.Err()` juste avant `s.Run`.

### 2.4 [P2] Image Docker et CI

- **`alpine:edge` non épinglée** (`Dockerfile:16`), déjà signalé en 2.3 : les
  builds ne sont pas reproductibles et une montée d'ORT peut casser
  `ortAPIVersion = 23` ou le chemin `libonnxruntime.so.1`. Épingler un digest
  et la version du paquet (`onnxruntime=1.31.1-r0`), puis laisser Dependabot
  ou Renovate proposer les mises à jour.
- **`wget` installé pour rien** : la busybox d'Alpine fournit déjà `wget`. Le
  `HEALTHCHECK` pourrait aussi appeler le binaire lui-même
  (`/app/server -healthcheck`).
- **`RUN chown` séparé** (`Dockerfile:27`), déjà signalé : la couche duplique
  le binaire et le modèle. Utiliser `COPY --chown=app:app`.
- **Go non aligné entre CI et image.** La CI fixe `go-version: "1.27"` alors
  que le builder Docker utilise `golang:1-alpine` (version flottante).
  Utiliser la même version, par exemple `golang:1.27-alpine`.
- **Actions GitHub épinglées par tag majeur** (`@v7`) et non par SHA : c'est
  un risque pour la chaîne d'approvisionnement, surtout pour le job qui a
  `packages: write`.
- **Image amd64 seulement.** Beaucoup de NVR tournent sur ARM (Raspberry Pi,
  NAS). Ajouter `linux/arm64` via QEMU ou un runner ARM, sachant qu'Alpine
  fournit `onnxruntime` pour aarch64.
- **Image construite deux fois en CI**, une fois avec `load` pour le smoke
  test et une fois pour le push. Le cache GHA limite le coût, mais pousser
  l'image déjà testée (`docker tag` + `docker push`) garantit que l'image
  publiée est exactement celle qui a été testée.

### 2.5 [P2] Téléchargement du modèle

`cmd/server/main.go:206-261`

- Pas de somme de contrôle (déjà signalé en 2.4). Ajouter `MODEL_SHA256`
  facultatif, vérifié après le téléchargement **et** sur un fichier déjà
  présent.
- `http.DefaultClient` n'a pas de délai de connexion propre : seul le délai
  global de 15 min s'applique. Combiné avec les nouvelles tentatives de 1.1,
  un délai de dial ou de TLS court (10 s) évite d'attendre 15 min sur un DNS
  mort.
- Un `.tmp` laissé par un crash précédent est écrasé, ce qui est correct. En
  revanche, un `MODEL_PATH` sur un volume en lecture seule donne une erreur
  peu explicite. Un message dédié aiderait.

### 2.6 [P3] Ergonomie de l'API

- **`X-Request-ID` du client ignoré** (déjà signalé) : réutiliser l'en-tête
  entrant s'il est court et en ASCII imprimable, pour corréler les logs avec
  ceux du NVR.
- **`/v1/models` incohérent** (déjà signalé) : `active` retire le suffixe
  `-e2e` alors que `models[].name` le garde. Exposer plutôt
  `models[].active: true`, ou utiliser le même nom des deux côtés.
- **Bruit flottant dans le JSON** : arrondir `confidence` à 4 décimales et
  les boîtes à 2 décimales (pixels) ou 6 décimales (normalisées), comme le
  fait déjà `smokeDetect`.
- **`/ready` sans détail** : ajouter `layout`, `pool_size` et
  `ort_version` à la réponse aide au diagnostic sans exposer de chemins.
- **Métriques** : il n'y a pas d'endpoint Prometheus. Un `/metrics` minimal
  serait utile en production : latence d'inférence, attente du pool,
  requêtes rejetées par code.

### 2.7 [P3] Dépôt et configuration

- `models_custom/yolo26s.onnx` (38 Mo) est versionné alors que la
  documentation le présente comme un modèle à fournir soi-même (déjà
  signalé). Il alourdit chaque clone. Le retirer de l'index (`git rm --cached`)
  et ajouter `models_custom/*.onnx` au `.gitignore`.
- `docker-compose.yml` utilise `LOG_LEVEL=debug` par défaut (déjà signalé) :
  passer à `info`.
- La configuration ne vérifie pas la cohérence entre `IMG_SIZE` et le modèle
  avant la dummy inference. L'erreur actuelle est correcte mais tardive, ce
  qui reste acceptable.

---

## 3. Tests manquants

- `cmd/server` n'a aucun test. `ensureModel` (téléchargement trop petit,
  statut ≠ 200, renommage atomique) se teste facilement avec `httptest`.
- Aucun test ne couvre l'arrêt pendant que des requêtes sont en file (1.3).
- Aucun test ne couvre `decodeE2E` avec un `class_id` hors table (1.4).
- Le test d'intégration ne tourne qu'en CI. Un `make test-integration` ou un
  script qui télécharge l'ORT glibc comme le fait la CI faciliterait les
  essais en local.

---

## 4. Synthèse

| # | Sujet | Priorité | Effort |
|---|---|---|---|
| 1.1 | Nouvelles tentatives de chargement + healthcheck sur `/ready` | P1 | S |
| 2.1 | Limite des requêtes en cours + 503 immédiat | P1 | M |
| 1.2 | `POOL_SIZE` / `INTRA_THREADS` à 0 dans Docker | P2 | XS |
| 1.3 | Arrêt propre sous charge | P2 | S |
| 1.4 | Classes hors COCO pour les modèles e2e | P2 | S–M |
| 2.2 | Réutilisation des tampons + `GOMEMLIMIT` | P2 | S |
| 2.3 | Annulation de l'inférence | P2 | M (binding) |
| 2.4 | Épinglage Docker/CI, arm64 | P2 | S |
| 2.5 | `MODEL_SHA256`, délais réseau | P2 | S |
| 1.5, 1.6, 2.6, 2.7 | Points mineurs | P3 | XS–S |

---

## 5. Correctifs appliqués

Cette revue a été suivie d'une passe de correction. Les constats restants sont
signalés explicitement.

| Point | Statut |
|---|---|
| 1.1 | Corrigé : 5 tentatives avec backoff 2 s→60 s, sortie non nulle sur erreur définitive, `stopping` pendant le SIGTERM, `HEALTHCHECK` sur `/ready` avec `start-period` 120 s. |
| 1.2 | Corrigé : `POOL_SIZE=0` et `INTRA_THREADS=0` par défaut dans l'image et le compose. |
| 1.3 | Corrigé : `MarkUnready`, mode `Drain()` du détecteur, expiration de `Shutdown` traitée comme un avertissement, second signal immédiat. |
| 1.4 | Partiellement corrigé : avertissement unique sur `class_id` hors table ; le chargement de labels (`LABELS_PATH`) reste à faire, le binding n'exposant pas les métadonnées ONNX. |
| 1.5 | Corrigé : `(1,anchors,6)` est reconnu par la formule `(s/8)² + (s/16)² + (s/32)²`. |
| 1.6 | Corrigé : tri avant cap 300, `http.ErrAbortHandler` relancé, `statusRecorder.Unwrap`, commentaire d'export corrigé. |
| 2.1 | Corrigé : file globale `4 × POOL_SIZE` avec `503` immédiat, sémaphore de décodage tenu jusqu'à la fin du letterbox. |
| 2.2 | Corrigé : tampons RGBA/tenseur réutilisés via `sync.Pool`, `GOMEMLIMIT` dérivé de la limite cgroup. |
| 2.3 | Partiellement corrigé : `ctx.Err()` vérifié avant `Run` ; la terminaison d'un run en cours demande toujours un correctif du binding amont. |
| 2.4 | Corrigé : digest Alpine et version ORT épinglés, actions épinglées par SHA, Go 1.27 aligné, image `amd64` testée puis publiée avec manifest `arm64`, `COPY --chown`. |
| 2.5 | Corrigé : `MODEL_SHA256`, timeouts dial/TLS, messages explicites pour volume en lecture seule. |
| 2.6 | Corrigé : `X-Request-ID` réutilisé, `models[].active`, arrondis JSON, détails `/ready`, endpoint `/metrics`. |
| 2.7 | Corrigé : `models_custom/yolo26s.onnx` retiré de l'index et ignoré, `LOG_LEVEL=info` dans le compose. |
| 3 | Tests ajoutés pour `ensureModel`, le délestage, la file, `X-Request-ID`, `/metrics`, le drain et la formule d'ancres ; `scripts/test-integration.sh` pour lancer le test réel en local. |

### 5.1 Détail des changements

- **Démarrage et arrêt** (`cmd/server/main.go`, `internal/detector/detector.go`,
  `internal/httpapi/server.go`, `Dockerfile`)
  - chargement du modèle réessayé avec backoff exponentiel plafonné ; les
    erreurs définitives (fichier/ORT absent, layout invalide) font sortir le
    process en code 1 ;
  - `HEALTHCHECK` sur `/ready`, `start-period` de 120 s ;
  - `MarkUnready()` et `Drain()` au SIGTERM : les requêtes en file échouent
    immédiatement en `503 server shutting down`, les inférences en cours
    terminent ;
  - expiration du drain traitée comme un avertissement (code 0), second
    signal immédiat.
- **Charge et mémoire** (`internal/httpapi/handlers.go`,
  `internal/httpapi/server.go`, `internal/detector/detector.go`,
  `cmd/server/main.go`)
  - file globale de requêtes `/v1/detect` limitée à `4 × POOL_SIZE`, rejet
    immédiat `503` + `Retry-After` ;
  - sémaphore de décodage conservé jusqu'à la fin du letterbox via
    `PreparedDetector`/`DetectPrepared` ;
  - tampons RGBA et tenseurs réutilisés par `sync.Pool` ;
  - `GOMEMLIMIT` calculé à 90 % de la limite cgroup quand la variable n'est
    pas définie.
- **Détecteur** (`internal/detector/detector.go`)
  - layout `(1, anchors, 6)` à 2 classes reconnu par la formule d'ancres ;
  - cap 300 appliqué après tri ;
  - avertissement unique pour les `class_id` hors table COCO ;
  - arrondis JSON : confiance 4 décimales, boîtes 2, boîtes normalisées 6 ;
  - vérification `ctx.Err()` avant `Session.Run`.
- **API HTTP** (`internal/httpapi/server.go`,
  `internal/httpapi/handlers.go`, `internal/httpapi/metrics.go`)
  - `X-Request-ID` entrant réutilisé s'il est court et ASCII imprimable ;
  - `models[].active` dans `/v1/models` ;
  - `layout`, `pool_size` et `ort_version` dans `/ready` ;
  - nouvel endpoint `/metrics` (Prometheus textuel minimal) ;
  - `Unwrap()` sur `statusRecorder` et relance de `http.ErrAbortHandler`.
- **Docker et CI** (`Dockerfile`, `docker-compose.yml`,
  `.github/workflows/docker-publish.yml`)
  - Alpine épinglé par digest, `onnxruntime=1.30.0-r0`, Go 1.27 aligné ;
  - actions GitHub épinglées par SHA, QEMU et manifest multi-arch
    `amd64`/`arm64` ;
  - image amd64 testée publiée directement, `COPY --chown`, `wget` redondant
    retiré ;
  - `POOL_SIZE=0`, `INTRA_THREADS=0`, `LOG_LEVEL=info` par défaut.
- **Téléchargement du modèle** (`cmd/server/main.go`,
  `internal/config/config.go`)
  - `MODEL_SHA256` vérifié sur le fichier existant et après téléchargement ;
  - délais dial/TLS courts et messages explicites pour les volumes en lecture
    seule.
- **Dépôt et documentation** (`API.md`, `openapi.yaml`, `README.md`,
  `scripts/export-onnx.py`, `.gitignore`, `models_custom/`)
  - `models_custom/yolo26s.onnx` retiré de l'index Git et ignoré ;
  - documentation mise à jour (nouveaux champs, limites, `/metrics`, arrêt,
    configuration) ;
  - commentaire d'export corrigé (`yolo26n-e2e.onnx`).

### 5.2 Vérifications

- `go test -race ./...` : OK.
- `go vet ./...` : OK.
- `go build ./...` : OK.
- `scripts/test-integration.sh` (ORT réel + `models/yolo26n.onnx`) : OK,
  5 détections sur `bus.jpg`.
- `docker build` : OK ; conteneur démarré avec ORT 1.30.0, `/ready` à 200,
  `/metrics` disponible, arrêt SIGTERM avec code 0.
- `scripts/test-api.sh` : 21/21 tests passés.

### 5.3 Reste ouvert

- **Labels custom (`LABELS_PATH`)** : non implémenté ; seul l'avertissement
  sur les `class_id` hors table a été ajouté. Le binding purego n'expose pas
  les métadonnées ONNX `names`.
- **Terminaison d'une inférence en cours** : le binding ne supporte pas
  `RunOptionsSetTerminate` ; seule la vérification `ctx.Err()` avant `Run` a
  été ajoutée.

---

## 6. Vérification de la passe de correction

Une relecture du commit `5f3ca3e` (« appliquer les correctifs de la revue
n°2 ») a été faite. Le code Go est correct sur les points sensibles :

- le tenseur ORT est libéré avant que le tampon retourne au `sync.Pool`
  (ordre des `defer`) ;
- le letterbox sur canevas réutilisé respecte `Stride` et réécrit tout le
  tenseur ;
- `releaseDecode` est idempotent (`sync.OnceFunc`) ;
- la session est rendue au pool quand le drain est détecté après
  l'acquisition.

Quatre régressions ont été trouvées et corrigées :

| # | Problème | Correction |
|---|---|---|
| 6.1 | **Course sur `/ready` à l'arrêt** (`cmd/server/main.go`). `MarkUnready()` était appelé avant de prendre `activeMu`. Un chargeur qui terminait entre-temps voyait `shuttingDown == false` et appelait `MarkReady()` : `/ready` restait alors à 200 pendant tout le drain. | `MarkUnready()` est appelé sous `activeMu`, après `shuttingDown = true`. |
| 6.2 | **CI : nom d'image en majuscules.** Les refs `ci-amd64-*` / `ci-arm64-*` étaient construites depuis `github.repository` (`loorisr/yolo-API`). Docker refuse les noms de dépôt en majuscules, donc `docker tag`, `docker push` et le build arm64 auraient échoué à chaque push sur `main`. Avant, `metadata-action` mettait les noms en minuscules. | Une étape `img` calcule le nom en minuscules (`${IMAGE_NAME,,}`), utilisé pour toutes les refs construites à la main. |
| 6.3 | **CI : labels OCI perdus et cache amd64 jamais écrit.** Les builds n'avaient plus `labels:`. Or `org.opencontainers.image.source` lie le paquet GHCR au dépôt. Le build amd64 avait aussi `cache-from` sans `cache-to`. | `labels:` ajouté aux deux builds. Le cache GHA est séparé par architecture (`scope=amd64` / `scope=arm64`), ce qui évite qu'un build écrase l'index de l'autre. |
| 6.4 | **CI : injection shell possible.** `${{ steps.meta.outputs.tags }}` était interpolé directement dans le script. Les tags viennent des noms de ref, qui peuvent contenir `$(…)`. | Les valeurs passent par `env:` (`TAGS`, `AMD64_REF`, `IMAGE`). |

Points relevés mais laissés en l'état :

- **`onnxruntime=1.30.0-r0` épinglé sur edge.** Alpine ne garde pas les
  anciennes versions d'un paquet. Le build échouera donc franchement à la
  prochaine montée d'ORT sur edge, et l'épinglage devra être mis à jour à la
  main ou par Renovate. Le digest de l'image n'épingle pas l'index `apk`.
  L'échec explicite reste préférable à une casse silencieuse. La version a
  été vérifiée : c'est bien celle de l'index edge actuel. La mention
  `1.31.1-r0` en §2.4 était erronée.
- **`GOMEMLIMIT` à 90 % de la limite cgroup.** Le calcul ne tient pas compte
  de la mémoire native d'ORT (poids, arènes), qui échappe au GC de Go. Le
  réglage n'est pas nuisible, mais il agit tard. Une marge plus large, de
  70 à 75 %, serait plus efficace si des OOM apparaissent.
- **Tags temporaires `ci-amd64-<run>` / `ci-arm64-<run>`.** Ils s'accumulent
  dans GHCR. Une règle de nettoyage des versions non taguées ou `ci-*` est
  à prévoir.
- **Panique `http.ErrAbortHandler` relancée.** La requête n'apparaît alors
  ni dans le log d'accès ni dans `/metrics`. C'est le comportement voulu par
  la bibliothèque standard.

Vérifications après correction : `gofmt`, `go vet ./...` et
`go test -race ./...` passent. Le workflow CI n'a pas pu être exécuté en
local : il sera validé au prochain push.
