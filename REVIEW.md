# Revue de code — bugs et améliorations

Revue complète du dépôt : code Go, Dockerfile, CI et documentation. Toutes
les mesures ont été faites avec le vrai modèle et ONNX Runtime 1.31.1, sur une
machine à 4 cœurs.

**Vérification :** `go vet` est propre et `go test -race ./...` passe, y
compris le test d'intégration sur le vrai modèle. `scripts/test-api.sh`
passe 21/21 contre le serveur recompilé.

---

## 1. Corrigé dans cette branche

| # | Problème | Correction | Fichiers |
|---|---|---|---|
| 1 | **La mémoire croissait avec la file d'attente.** Chaque requête en attente d'une session gardait en mémoire toute son image décodée (jusqu'à environ 64 Mio en RGBA 8 bits). | Le letterbox est fait **avant** l'attente d'une session : une requête en file ne garde plus que le tenseur d'entrée, de taille fixe (environ 4,7 Mio). La session n'est plus bloquée sans rien faire pendant le pré-traitement. | `internal/detector/detector.go` |
| 2 | **La taille du pool ignorait la limite CPU du conteneur.** `POOL_SIZE=0` et `INTRA_THREADS=0` utilisaient `runtime.NumCPU()`, soit le nombre de cœurs de l'hôte : `docker run --cpus 2` sur un hôte à 32 cœurs créait 32 sessions. | Le calcul utilise `runtime.GOMAXPROCS(0)`, qui respecte le quota cgroup. | `internal/config/config.go` |
| 3 | **`POOL_SIZE` négatif était accepté sans erreur** (traité comme « auto »). | Rejeté avec une erreur explicite ; `0` reste la valeur « auto ». Un test a été ajouté. | `internal/config/config.go`, `config_test.go` |
| 4 | **Les routes inconnues renvoyaient un 404 en `text/plain`**, ce qui contredisait « toutes les erreurs sont en JSON ». | Un handler `/` renvoie l'enveloppe `{error, request_id}`. Un test a été ajouté. | `internal/httpapi/server.go`, `handlers_test.go` |
| 5 | **Un `Detect` après `Close` attendait 30 s** avant d'échouer. | Il renvoie immédiatement `ErrClosed`, et le handler répond `503 server shutting down`. | `detector.go`, `handlers.go` |
| 6 | **Le modèle était chargé une fois de trop** au démarrage (session de sondage du layout jetée). | La session de sondage est réutilisée comme premier membre du pool. | `detector.go` |
| 7 | **La documentation divergeait du code.** | Corrigé : lecture multipart (`MultipartReader`, pas `ParseMultipartForm`), `ApproxBiLinear`, `MODEL_PATH` par défaut dans compose, tailles réelles des modèles, borne mémoire des PNG 16 bits, défauts du pool, code 404, description OpenAPI (export raw ou e2e). | `API.md`, `openapi.yaml` |

### Mesure : mémoire en rafale

Conditions : `POOL_SIZE=1`, modèle `yolo26s`, 100 requêtes simultanées avec
des JPEG de 4096×4096.

| | Pic mémoire (VmHWM) |
|---|---|
| Avant | **2,6 Go** |
| Après | **1,1 Go** |

---

## 2. Constaté mais non modifié (à décider)

Ce sont des choix de comportement ou d'empaquetage. Je ne les ai pas tranchés.

1. **Un échec de chargement du modèle laisse le serveur « sain » pour toujours.**
   Avec un `MODEL_PATH` invalide ou une bibliothèque ORT absente, `/health`
   reste à 200 et `/ready` à 503 indéfiniment. Le `HEALTHCHECK` Docker passe
   donc, et `restart: unless-stopped` ne redémarre jamais le conteneur.
   *Recommandation :* quitter avec un code non nul en cas d'échec de
   chargement, ou faire pointer le healthcheck sur `/ready` avec un
   `start-period` plus long.
2. **Aucun délestage de charge.** Le nombre de requêtes en cours n'est pas
   borné, et l'attente du sémaphore de décodage n'a pas de timeout. Sous une
   surcharge prolongée, une requête peut dépasser le `WriteTimeout` de 60 s :
   le client voit alors une connexion coupée au lieu d'un 503.
   *Recommandation :* plafonner les requêtes en cours et répondre 503 avec
   `Retry-After` immédiatement au-delà, ce qui borne aussi strictement la
   mémoire.
3. **Image de runtime `alpine:edge` non épinglée.** Les builds ne sont pas
   reproductibles. Une montée de version d'ORT sur edge peut casser le chemin
   codé en dur `libonnxruntime.so.1` ou la version d'API C 23 sans aucun
   changement de code.
4. **Le téléchargement `MODEL_URL` n'est pas vérifié.** Il n'y a pas de
   somme de contrôle. Tout fichier déjà présent à `MODEL_PATH`, même vide ou
   tronqué, est accepté tel quel.
5. **Nommage incohérent dans `/v1/models`.** `active` retire le suffixe
   `-e2e`, mais la liste `models[]` ne le fait pas : `active` peut ne
   correspondre à aucune entrée de la liste.
6. **Détection du layout ambiguë pour les modèles à 2 classes.** Un export raw
   transposé `(1, anchors, 6)` serait pris pour un modèle e2e `(1, N, 6)`.
7. **Points mineurs :**
   - Confiances et boîtes sérialisées avec du bruit flottant
     (`0.9031668305397034`) ; un arrondi réduirait la taille des réponses.
   - `models_custom/yolo26s.onnx` (38 Mo) est versionné dans git, alors que la
     documentation le présente comme un modèle à fournir soi-même.
   - `docker-compose.yml` utilise `LOG_LEVEL=debug` par défaut, ce qui
     journalise chaque sonde de santé.
   - Dans le Dockerfile, la couche `RUN chown` séparée duplique le binaire et
     le modèle dans l'image ; `COPY --chown=app:app` l'évite.
   - Un en-tête `X-Request-ID` reçu du client n'est pas réutilisé ; c'est utile
     pour corréler les logs avec ceux du NVR.

---

## 3. État de la branche

- Branche : `claude/bugs-improvement-review-jhqk1j`
- Le push vers GitHub a échoué (403 : l'application GitHub Claude n'a pas
  accès à `loorisr/yolo-API`). Les commits sont dans l'archive zip, avec le
  dossier `.git`. Pour les publier : `git push -u origin claude/bugs-improvement-review-jhqk1j`.
