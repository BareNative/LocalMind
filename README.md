# LocalMind

[![CI](https://github.com/BareNative/LocalMind/actions/workflows/ci.yml/badge.svg)](https://github.com/BareNative/LocalMind/actions/workflows/ci.yml)

Inférence locale de grands modèles de langage sur du matériel courant : une carte graphique de 16 à 32 Go, la mémoire
vive de la machine et son SSD. LocalMind mesure ce que la machine sait réellement faire (débits mémoire, PCIe, SSD),
répartit les poids du modèle entre VRAM, RAM et SSD d'après ces mesures, et montre tout dans une interface en direct.

La cible principale est **Mistral 5 Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95 milliards de paramètres dont
6,7 actifs par token, 59 Gio) : un mélange d'experts dont chaque token ne lit que 280 des 14 336 experts, ce qui rend
la répartition sur trois niveaux de stockage praticable.

C++23 (modules), [WebFront](https://github.com/ambroise-leclerc/WebFront) pour l'interface,
[cppmcache](https://github.com/ambroise-leclerc/cppmcache) comme cache de compilation.

## État

| Partie | État |
| --- | --- |
| Inventaire matériel, télémétrie, sondes de débit (RAM, PCIe, SSD) | fonctionne sous Linux, Windows et macOS |
| Hugging Face : recherche, lecture d'un dépôt sans le télécharger, téléchargements reprenables | fonctionne |
| Planificateur de placement VRAM / RAM / SSD | fonctionne ; vitesses estimées à partir des débits |
| Tokenizer Tekken (v15) et format de conversation | fonctionne ; comparé jeton à jeton à `mistral-common` (tests/data, `tools/gen_tokenizer_reference.py`) |
| Moteur Mistral 5 Nano sur CPU (référence) | fonctionne : texte, raisonnement, émulation FP8 de l'entraînement |
| API HTTP compatible OpenAI (`/v1/models`, `/v1/chat/completions` en flux, raisonnement séparé, appel de fonctions) | fonctionne en local ; testée avec le client Python d'OpenAI |
| Moteur GPU Vulkan : tronc et tête en VRAM, cache d'experts rempli à la demande, experts absents calculés par le CPU | fonctionne sur Radeon (RADV) ; sur Apple M2 (MoltenVK), essayé sur un checkpoint synthétique seulement ; pas encore sur NVIDIA ni Intel |
| Prédiction multi-tokens (MTP) : brouillon de trois tokens jugé par le tronc | fonctionne ; accélère sur CPU, ralentit sur GPU, où elle n'est donc pas chargée ([ADR 0010](docs/adr/0010-charger-le-drafter-la-ou-il-accelere.md)) |
| Niveau SSD explicite (lecture directe), profil d'usage persistant, image | à faire |
| Anciens modèles Mistral (denses) | détectés et planifiés, pas encore exécutés |

Mesuré sur la machine de développement (Ryzen 9 3900X, 96 Gio de DDR4, Radeon AI PRO R9700 32 Go, Linux, RADV),
Mistral 5 Nano, génération gloutonne de 400 tokens :

| Configuration | tokens/s |
| --- | --- |
| CPU seul (12 cœurs) | 3,8 |
| Tronc et tête sur le GPU, experts routés sur le CPU | 10,8 |
| Tronc, tête et cache de 6 680 experts (47 % du modèle) sur le GPU | 14,0 |

Avec 47 % des experts en cache, 91 % des lectures d'experts sont servies par le GPU.

Avec la prédiction multi-tokens (même machine, génération gloutonne de 120 tokens, trois prompts) :

| Calcul | sans MTP (tokens/s) | avec MTP (tokens/s) |
| --- | --- | --- |
| CPU seul | 3,0 à 3,2 | 3,3 à 3,8 (+5 à +26 %) |
| GPU | 9,1 à 9,8 | 5,1 à 6,4 (−35 à −43 %) |

`--mtp on|off` force le choix que fait sinon le plan de placement.

## Construire

Prérequis : CMake ≥ 3.31, Ninja, un compilateur C++23 avec modules (GCC 16, Clang 20+, MSVC 19.40+), le SDK Vulkan
(facultatif : sondes et moteur GPU), `curl` dans le PATH (téléchargements), et pour la fenêtre native le moteur de la
plateforme (WebKitGTK 6.0 sous Linux, WebView2 sous Windows, WKWebView sous macOS).

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build
```

Les tests sont des scénarios du framework BDD de WebFront ; CTest en compte un par scénario, et saute ceux dont la machine
n'a pas les moyens (voir ci-dessous). `build/localmind_tests --list` les liste, `--exact "<titre>"` en lance un.

Deux contrôles s'ajoutent quand leur variable d'environnement est donnée :

- `LOCALMIND_TEST_TEKKEN=<tekken.json>` : le tokenizer est comparé jeton à jeton aux ids de `mistral-common` (la CI le fait) ;
- `LOCALMIND_TEST_SOFTWARE_GPU=1` : les produits Vulkan, puis le moteur GPU entier sur un checkpoint synthétique, sont aussi comparés à ceux du CPU sur un rastériseur logiciel (lavapipe, avec
  `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`) ; sans GPU, c'est ce que fait la CI sous Linux ;
- `LOCALMIND_TEST_MODEL=<owner/name>` : une course longue avec le vrai modèle (par défaut 2 600 tokens, donc au-delà de
  `dsa.topk`, où l'indexeur de l'attention sparse intervient) ; `LOCALMIND_TEST_GPU=<index Vulkan>` (sinon le CPU) et
  `LOCALMIND_TEST_CONTEXT=<tokens>` la règlent ; elle vérifie la sélection de l'indexeur, le cache en FP8 et la réponse.

WebFront est pris dans `../WebFront` s'il existe, sinon téléchargé. cppmcache est utilisé comme lanceur de
compilateur s'il est trouvé (`-DLOCALMIND_CPPMCACHE=<chemin>` pour le désigner, `OFF` pour s'en passer).

Les exécutables produits par la CI (artefacts de chaque exécution, 14 jours) sont des archives `tar.gz` pour Linux et macOS
et un dossier pour Windows. Ce sont des binaires d'essai, pas des versions : celui de Linux est construit sur Ubuntu 26.04 et demande une glibc au moins
aussi récente. Le runtime C++ de GCC y est lié statiquement ; il faut le chargeur Vulkan
(`libvulkan1`) et, pour la fenêtre native, WebKitGTK 6.0. Sous macOS, les bibliothèques de LLVM, le chargeur Vulkan et
MoltenVK sont dans l'archive. Sous Windows, le pilote Vulkan est celui de la carte graphique.

## Utiliser

```sh
build/localmind                      # interface dans une fenêtre native
build/localmind --headless           # serveur seul : ouvrir http://127.0.0.1:9002/ dans un navigateur
build/localmind --probe              # inventaire matériel en JSON
build/localmind --bench              # sondes de débit
build/localmind --inspect mistralai/NemoChonk-Nano-95B-A7B-Preview    # contenu et placement d'un dépôt
build/localmind --run mistralai/NemoChonk-Nano-95B-A7B-Preview --prompt "Bonjour" --effort low
```

En mode headless l'interface n'écoute que sur la machine locale ; pour y accéder à distance, passez par un tunnel SSH
ou donnez `--address 0.0.0.0 --allow-origin http://hôte:9002` (aucune authentification n'est fournie pour l'interface ; l'API, elle, exige un jeton, voir plus bas).

Les modèles sont cherchés dans le cache Hugging Face (`~/.cache/huggingface/hub`) et dans le dossier de LocalMind
(`--models <dossier>` ou `LOCALMIND_MODELS`). Un jeton `HF_TOKEN` est transmis pour les dépôts à accès restreint.

## API compatible OpenAI

Le modèle chargé (dans l'interface) est servi sur le même port, sous `/v1` :

```sh
build/localmind --headless          # puis charger un modèle dans l'interface
```
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:9002/v1", api_key="inutile")
for chunk in client.chat.completions.create(model="mistralai/NemoChonk-Nano-95B-A7B-Preview", stream=True,
                                            messages=[{"role": "user", "content": "Bonjour"}], reasoning_effort="low"):
    delta = chunk.choices[0].delta
    print(getattr(delta, "reasoning_content", None) or delta.content or "", end="")
```

- `GET /v1/models` : le modèle chargé ; `POST /v1/chat/completions` : réponse entière ou flux (`stream`, `stream_options.include_usage`).
- Le raisonnement du modèle (`[THINK]`) est renvoyé à part, dans `reasoning_content` (message ou delta), jamais dans `content`.
- Réglages : `reasoning_effort` (`minimal` et `low` valent `low`, `medium` et `high` valent `high`, `xhigh` et `max` valent `max` ; absent : le défaut du modèle), `temperature`, `top_p`, `min_p`
  (hors de l'API d'OpenAI : `extra_body={"min_p": 0.01}` avec le client Python), `seed`, `max_tokens` ou `max_completion_tokens` (4 096 par défaut).
- `model` est le nom du modèle chargé (celui de `/v1/models`, ou sa dernière partie) ; un autre nom reçoit 404 plutôt qu'une réponse du mauvais modèle.
- Un client qui s'en va (ou dont la requête expire) interrompt la génération, même pendant la lecture du prompt : le serveur envoie un commentaire SSE
  (`: keep-alive`) ou une espace, toutes les 5 s au repos, pour s'en apercevoir.
- Appel de fonctions au format de Mistral : `tools` est écrit dans le prompt (`[AVAILABLE_TOOLS]`), les appels du modèle
  (`[TOOL_CALLS]nom[ARGS]{arguments}`) reviennent dans `tool_calls` (en flux : le nom une fois, puis les arguments par morceaux ;
  `finish_reason` vaut `tool_calls`), et les résultats repartent dans des messages `tool` (`[TOOL_RESULTS]`). Le modèle décide
  seul d'appeler une fonction : `tool_choice` vaut `auto` ou `none` (aucune fonction offerte), jamais une fonction imposée ; `strict: true` est refusé (400), les arguments n'étant pas contraints au schéma.
  Le format du prompt est comparé jeton à jeton à `mistral-common`.
- Un seul choix (`n = 1`), du texte seulement. Une génération à la fois : les requêtes suivantes attendent leur tour.
- Sur la machine locale (le défaut), l'API est ouverte à ses clients mais pas aux pages web d'autres sites (en-tête `Origin`)
  ni aux noms qui pointeraient ici (en-tête `Host`). Avec `--address 0.0.0.0` (ou toute autre adresse que la machine locale)
  un jeton d'accès est exigé : `--api-token <jeton>` ou `LOCALMIND_API_TOKEN`, sinon LocalMind en invente un et l'affiche au
  démarrage. Le client le donne comme clé d'API (`Authorization: Bearer <jeton>`) ; un jeton absent ou faux reçoit 401.
  `--api-token` peut aussi protéger l'API sur la machine locale. Le jeton ne protège que `/v1` : l'interface reste sans
  authentification (voir plus haut), et l'API n'a ni TLS ni CORS (derrière un tunnel SSH ou un proxy TLS pour sortir d'un réseau de confiance).
- `--mock-model <tekken.json>` sert un modèle scripté (le vrai tokenizer, des réponses fixes) pour essayer un client ou la CI sans les 59 Gio :
  `tools/check_openai_client.py` y fait tenir des conversations au client Python d'OpenAI.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) : organisation du code, placement, moteur, feuille de route.
- [docs/adr/](docs/adr) : les décisions d'architecture et leurs raisons.
- [docs/spec/](docs/spec) : spécifications du modèle tirées de l'implémentation de référence de Mistral
  (attention linéaire GDP, attention sparse, MXFP8, MTP).

## Licence

Apache License 2.0 ou CeCILL-B, au choix (`SPDX-License-Identifier: Apache-2.0 OR CECILL-B`), comme WebFront : voir [LICENSE](LICENSE)
et l'[ADR 0005](docs/adr/0005-licence.md). Les poids des modèles ont la licence de leurs auteurs.
