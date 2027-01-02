<div align="center">

# LocalMind

**Exécutez en local Mistral 5 et d'autres grands modèles de langage, sur tout matériel.**

Moteur d'inférence Mistral 5 en local, en C++23 · GPU par Vulkan · API compatible OpenAI · sans Python

[![CI](https://github.com/BareNative/LocalMind/actions/workflows/ci.yml/badge.svg)](https://github.com/BareNative/LocalMind/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/BareNative/LocalMind)](https://github.com/BareNative/LocalMind/releases)
[![Licence](https://img.shields.io/badge/licence-EUPL--1.2%20OR%20commercial-blue)](../LICENSE)

[English](../README.md) · **Français** · [Deutsch](README.de.md) · [Español](README.es.md)

</div>

LocalMind est un moteur et une interface open source pour l'**inférence locale de LLM** dont le but est de **tourner sur tout matériel** :
avec une grosse carte graphique, une petite ou aucune. Un modèle n'a pas à tenir dans la carte graphique : LocalMind mesure ce que la machine sait réellement
faire (débits mémoire, PCIe, SSD), répartit les poids entre VRAM, RAM et SSD d'après ces mesures, et montre tout en direct.

La cible principale est **Mistral 5 Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview` : 95 milliards de paramètres dont
6,7 actifs par token, 59 Gio). C'est un mélange d'experts dont chaque token ne lit que 280 des 14 336 experts, ce qui rend
la répartition sur trois niveaux de stockage praticable. Il exécute aussi les modèles Mistral denses (7B v0.3, Nemo, Small, Ministral, Ministral 3) et Mistral Small 4.

Écrit en C++23 (modules), avec [WebFront](https://github.com/ambroise-leclerc/WebFront) pour l'interface et
[cppmcache](https://github.com/ambroise-leclerc/cppmcache) comme cache de compilation.

## Pourquoi LocalMind

- **Des modèles plus grands que votre VRAM** : trois niveaux de stockage, les experts les plus sollicités au plus près du calcul.
- **Un placement mesuré** : le plan part des débits de votre machine, pas de sa fiche technique.
- **Mistral 5 d'abord** : Mistral 5 Nano, un mélange d'experts de 95 milliards de paramètres, est la cible principale.
- **Vulkan aujourd'hui, d'autres moteurs ensuite** : ROCm, CUDA et d'autres sont la prochaine étape ; sans GPU, le moteur CPU fait le travail.
- **Une API prête à brancher** : compatible OpenAI, avec flux, raisonnement séparé et appel de fonctions.
- **Vos données restent chez vous** : l'inférence tourne sur votre machine ; le modèle est téléchargé une fois depuis Hugging Face.
- **Vous voyez ce qui se passe** : matériel, placement, moteur et requêtes en direct.
- **Vérifié contre des références** : tokenizers contre `mistral-common`, modèles denses contre `transformers`.

## Visite

**Le banc d'essai** : ouvert sans option, LocalMind montre ce que vaut la machine. Il essaie ses optimisations une à une, donne un score et classe les meilleures configurations, au choix. Ce qui rend les réponses moins fidèles est mesuré à part, dit combien de tokens il change et ne s'active jamais seul. Il propose ensuite les modèles et les quantifications qui conviennent à la machine.

![Banc d'essai : la machine dessinée, l'optimisation à l'essai contre celle en place, et le classement provisoire (chiffres d'exemple)](images/benchmark.png)

**La machine** : composants, bus et débits mesurés, en direct.

![Vue de la machine : SSD, processeur, mémoire et GPU reliés par leurs bus, avec les débits mesurés](images/machine.png)

**Le placement** : ce que contient un modèle, et où irait chacune de ses parties.

![Fiche du modèle : composition des poids et répartition entre VRAM, RAM et SSD](images/models.png)

**La conversation** : la réponse, le temps passé dans chaque partie du modèle et le cache d'experts.

![Conversation avec Mistral 5 Nano à côté des chiffres du moteur](images/chat.png)

**Le suivi en direct** : raisonnement, chronologie du moteur et appels d'outils, que la requête vienne de l'interface ou de l'API.

![Panneaux de suivi d'une requête : raisonnement, moteur et outils](images/live.png)

**Dans le modèle** : à la demande, les experts que chaque token emploie, où ils ont été calculés, et la force de chaque flux du résiduel le long des couches. Un second interrupteur ajoute l'espace latent : un nuage des tokens d'après leurs états cachés, et ce que le modèle répondrait s'il s'arrêtait à chaque couche. Il montre le texte des tokens ; les états restent en mémoire et sont oubliés quand la vue se ferme. Chacun de ces panneaux peut passer dans sa propre fenêtre.

## État

| Partie | État |
| --- | --- |
| Inventaire matériel, télémétrie, sondes de débit (RAM, PCIe, SSD) | fonctionne sous Linux et Windows (sans la température du processeur sous Windows) ; sous macOS, les sondes ont été exécutées sur un Apple M2 |
| Hugging Face : recherche, lecture d'un dépôt sans le télécharger, téléchargements reprenables | fonctionne |
| Planificateur de placement VRAM / RAM / SSD | fonctionne ; vitesses estimées à partir des débits |
| Tokenizers Tekken (v3 à v15) et SentencePiece (v3), avec leurs formats de conversation | fonctionne ; comparé jeton à jeton à `mistral-common` |
| Moteur Mistral 5 Nano sur CPU (référence) | fonctionne : texte, raisonnement, émulation FP8 de l'entraînement |
| API HTTP compatible OpenAI (flux, raisonnement séparé, appel de fonctions) | fonctionne en local ; testée avec le client Python d'OpenAI |
| Moteur GPU Vulkan : tronc et tête en VRAM, cache d'experts rempli à la demande, experts absents calculés par le CPU | fonctionne sur Radeon (RADV), sur une GeForce RTX 4060 Ti (Windows) et sur un Apple M2 de 16 Go (MoltenVK), sans cache d'experts sur ce dernier ; pas encore essayé sur Intel |
| Moteur HIP pour les cartes AMD, choisi par `--device-api hip` ([mesures](inference/hip.md)) | facultatif, sous Linux seulement, construit avec `-DLOCALMIND_HIP=ON` ; essayé sur une seule carte, une Radeon AI PRO R9700 ; revient à Vulkan en disant pourquoi quand il ne peut pas servir |
| Moteur CUDA pour les cartes NVIDIA, utilisé par défaut là où il est construit, sauf si la carte vérifie les jetons du modèle brouillon ; `--device-api vulkan` pour Vulkan ([mesures](inference/cuda.md)) | facultatif, sous Linux et Windows, construit avec `-DLOCALMIND_CUDA=ON` ; essayé sur une seule carte, une GeForce RTX 4060 Ti ; revient à Vulkan en disant pourquoi quand il ne peut pas servir |
| Moteur Metal pour les puces Apple, employé par défaut sur elles (`--device-api vulkan` pour l'autre) ([mesures](inference/metal.md)) | construit par défaut, à partir de macOS 15 ; essayé sur une seule puce, un M2 ; revient à Vulkan en disant pourquoi quand il ne peut pas servir |
| Moteur Direct3D 12 pour Windows, choisi par `--device-api d3d12` ([mesures](inference/d3d12.md)) | construit par défaut sous Windows ; essayé sur une seule carte, une GeForce RTX 4060 Ti ; revient à Vulkan en disant pourquoi quand il ne peut pas servir |
| Prédiction multi-tokens (MTP) : brouillon de trois tokens jugé par le tronc | fonctionne ; accélère sur CPU, et avec Vulkan sur une carte graphique qui lit tous les experts en RAM ; pas chargée ailleurs ([ADR 0122](adr/0122-charger-le-drafter-a-cote-d-une-carte-qui-lit-tous-les-experts.md), [ADR 0010](adr/0010-charger-le-drafter-la-ou-il-accelere.md), [ADR 0025](adr/0025-mtp-quand-la-carte-ne-garde-qu-une-partie-des-experts.md)) |
| Niveau SSD : les experts qui ne tiennent pas en RAM sont lus par E/S directes dans une arène en RAM ([ADR 0013](adr/0013-lectures-directes-des-experts.md)) | fonctionne sous Linux, Windows et macOS |
| Profil d'usage des experts gardé d'une session à l'autre utilisé par le planificateur et pour remplir les caches d'experts au chargement ([ADR 0014](adr/0014-profil-d-usage-des-experts.md)) | fonctionne |
| Experts routés d'un bloc lancés avant son mélangeur, pendant la génération ([ADR 0015](adr/0015-experts-lances-avant-le-melangeur.md)) | fonctionne ; 8 à 14 % de tokens/s en plus avec un GPU, aucun gain sans |
| Images (PNG, JPEG) avec Mistral 5 Nano, dans l'interface, l'API et `--run --image` | fonctionne ; pour une image de 1024×768 sur la machine de développement, la réponse commence après environ 75 s, dont 12 dans l'encodeur vision sur le GPU ; sur le CPU, l'encodeur seul prend environ deux minutes et demie |
| Modèles Mistral denses (7B v0.3, Nemo, Small, Ministral) | s'exécutent sur le CPU, les couches qui tiennent en VRAM sur le GPU ; logits comparés à `transformers`. les fichiers GGUF de ces modèles (Q8_0, Q6_K, Q4_K, [ADR 0019](adr/0019-lire-les-gguf-des-modeles-denses.md)) s'exécutent aussi, désignés par `dépôt:quantification` ; Mistral 7B Instruct v0.3 en Q4_K_M donne les mêmes mots sur le CPU et sur le GPU. Ministral 3 s'exécute à partir de ses poids FP8 publiés ([ADR 0087](adr/0087-lire-ministral-3-en-fp8.md)), en texte seulement |
| Mistral Small 4 (119B, 128 experts par couche) | en texte seulement ; comparé à `transformers` sur un petit modèle aléatoire, puis exécuté avec ses poids publiés (121 Go) ; les experts qui ne tiennent pas en VRAM sont calculés par le CPU : 2 à 3,5 tokens/s avec 32 Go de VRAM et 96 Go de RAM ([ADR 0096](adr/0096-mistral-small-4-dans-le-moteur-dense.md), [ADR 0097](adr/0097-suivre-apply-scale-pour-l-attention-latente.md)) |

## Performances

Mesuré sur la machine de développement (Ryzen 9 3900X, 96 Gio de DDR4, Radeon AI PRO R9700 32 Go, Linux, RADV), Mistral 5
Nano, 256 tokens à température 0 par l'API, avec les réglages par défaut de la version 0.7 et les moteurs de copie de la carte (trois courses chacun, 20 secondes après que le modèle est prêt) :

| Prompt | Premier token | Génération (tokens/s) |
| --- | --- | --- |
| Prose, 2 077 tokens | 1,1 à 1,2 s | 94 à 95 |
| Code, 2 077 tokens | 1,2 à 1,3 s | 101 |
| Prose, 11 439 tokens | 5,3 à 5,4 s | 102 à 103 |

Deux demandes traitées ensemble, avec des prompts courts, donnent 125 à 129 tokens/s en tout, et quatre 175 à 182 ([mesures](adr/0199-repondre-a-plusieurs-demandes-a-la-fois.md)).

Par défaut, certaines matrices de la carte sont arrondies à six bits par poids, là où la carte a des matrices coopératives pour elles ou est pilotée par CUDA, et à un octet ailleurs. Cela change les réponses ;
`--six-bit-trunk off` garde un octet : de 3 % plus rapide à 14 % plus lent selon le texte, avec des réponses un peu plus proches de celles du modèle ([ADR 0175](adr/0175-arrondir-sur-six-bits-par-defaut.md)).
`--whole-trunk off` rend les valeurs du modèle, à 59 à 68 tokens/s avec la version 0.4 ([ADR 0152](adr/0152-arrondir-par-defaut-les-matrices-bf16-de-la-carte.md)).
Le CPU seul (12 cœurs) donne 3,0 à 3,2 tokens/s, et 3,3 à 3,8 avec la prédiction multi-tokens.

Sur une GeForce RTX 4060 Ti 16 Go, dont la mémoire tient un sixième des experts, une passe va couche par couche avec une
seule proposition : la prédiction multi-tokens y fait jeu égal avec la lecture token par token (3,5 à 3,9 tokens/s dans les
deux cas), alors qu'elle divisait la vitesse par deux ([ADR 0025](adr/0025-mtp-quand-la-carte-ne-garde-qu-une-partie-des-experts.md)).

`--mtp on|off` force le choix que fait sinon le plan de placement.

### Sur les machines visées

Mistral 5 Nano, génération gloutonne. Les courses diffèrent par leur longueur et leur prompt : ce sont des ordres de grandeur, pas un banc d'essai des machines.

| Machine | tokens/s | Ce qui a été exécuté |
| --- | --- | --- |
| Ryzen 9 3900X, 96 Gio, Radeon AI PRO R9700 32 Go (Linux) | 94 à 103 | 256 tokens, environ 7 000 experts en cache sur le GPU, les autres lus en RAM |
| Core i7-8700, 16 Go, GeForce RTX 4060 Ti 16 Go (Windows) | 3,6 | 100 tokens, environ 2 300 experts en cache sur le GPU, le reste depuis la RAM et le SSD |
| MacBook Air M2, 16 Go (macOS, Metal) | 2,6 | 200 tokens, tronc et tête sur le GPU (4,3 Go, arrondis sur 8 bits), sans cache d'experts |

## Pour commencer

### Télécharger

La [page des versions](https://github.com/BareNative/LocalMind/releases) propose des binaires d'essai pour Linux, macOS et
Windows. Le modèle n'est pas inclus : LocalMind le télécharge depuis Hugging Face.

- **Linux** : construit sur Ubuntu 26.04, il demande une glibc au moins aussi récente, le chargeur Vulkan (`libvulkan1`)
  et, pour la fenêtre native, WebKitGTK 6.0.
  Avec une carte AMD dédiée, `--copy-engines` fait montrer par le pilote Mesa les moteurs de copie de la carte, ce qu'il dit expérimental : les prompts
  étaient lus 5 à 10 % plus vite sur la nôtre. L'option est éteinte par défaut ; le mode banc d'essai mesure ce qu'elle apporte sur votre machine, et l'active si vous le voulez ([ADR 0134](adr/0134-copier-les-experts-par-les-moteurs-de-copie.md)).
- **macOS** : les bibliothèques de LLVM, le chargeur Vulkan et MoltenVK sont dans l'archive. Les binaires ne sont pas
  notarisés ; après extraction, lancez `xattr -dr com.apple.quarantine .` dans ce dossier.
- **Windows** : le pilote Vulkan est celui de la carte graphique.

### Construire

Il vous faut CMake ≥ 3.31, Ninja et un compilateur C++23 avec modules (GCC 16, Clang 20+, MSVC 19.40+). Le SDK Vulkan est
facultatif (sondes et moteur GPU). `curl` doit être dans le PATH (téléchargements). La fenêtre native utilise
WebKitGTK 6.0 sous Linux, WebView2 sous Windows et WKWebView sous macOS. Quand la fenêtre ne peut pas s'ouvrir (pas de moteur web), LocalMind dit
pourquoi et sert l'interface pour un navigateur web.

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build
```

WebFront est pris dans `../WebFront` s'il existe, sinon téléchargé. cppmcache sert de lanceur de compilateur s'il est
trouvé (`-DLOCALMIND_CPPMCACHE=<chemin>` pour le désigner, `OFF` pour s'en passer).

`-DLOCALMIND_HIP=ON` ajoute le backend HIP des cartes AMD sous Linux : il demande les
en-têtes de HIP 7 (`libamdhip64-dev`) pour construire, et ROCm seulement quand on s'en sert.

`-DLOCALMIND_CUDA=ON` ajoute le backend CUDA des cartes NVIDIA sous Linux et Windows : il demande
le kit CUDA 12 ou 13 pour construire, et le seul pilote de la carte pour s'exécuter.

### Utiliser

```sh
build/localmind                      # interface dans une fenêtre native, sur le banc d'essai
build/localmind --headless           # serveur seul : ouvrir http://127.0.0.1:9002/ dans un navigateur
build/localmind --probe              # inventaire matériel en JSON
build/localmind --bench              # sondes de débit
build/localmind --inspect mistralai/NemoChonk-Nano-95B-A7B-Preview    # contenu et placement d'un dépôt
build/localmind --suggest                                             # les modèles proposés pour cette machine
build/localmind --run mistralai/NemoChonk-Nano-95B-A7B-Preview --prompt "Bonjour" --effort low
build/localmind --run mistralai/NemoChonk-Nano-95B-A7B-Preview --image photo.jpg --prompt "Que montre cette image ?"
```

En mode headless, l'interface n'écoute que sur la machine locale ; pour y accéder à distance, passez par un tunnel SSH ou
donnez `--address 0.0.0.0 --allow-origin http://hôte:9002` (l'interface n'a aucune authentification ; l'API, elle, exige
un jeton, voir plus bas). `--allow-origin` est l'adresse qu'écrivent les autres machines : le serveur ne répond sous aucun autre nom que
celui-là et ceux de la machine locale.

Les modèles sont cherchés dans le cache Hugging Face (`~/.cache/huggingface/hub`) et dans le dossier de LocalMind
(`--models <dossier>` ou `LOCALMIND_MODELS`). Un jeton `HF_TOKEN` est transmis pour les dépôts à accès restreint.

Quand les experts routés ne tiennent pas tous en mémoire, ils sont lus par E/S directes, selon le plan de placement ;
`--expert-ram <Gio>` fixe la taille de cette arène pour `--run` (0 : les fichiers de poids restent projetés en mémoire).
Quand la mémoire le permet, une carte dédiée lit les experts qu'elle n'a pas dans une telle arène, verrouillée en mémoire :
environ 45 Gio avec Mistral 5 Nano.
Le pilote limite la mémoire qu'une carte atteint, pour tous les programmes ensemble (la moitié par défaut avec `amdgpu`) :
LocalMind leur en laisse un huitième, et y lit alors moins d'experts ([ADR 0150](adr/0150-laisser-de-la-memoire-partagee-aux-autres-programmes.md)).

`--vram <Gio>` limite la mémoire du périphérique que `--run` donne aux poids ; ce qui n'y tient pas reste sur le CPU.

`localmind --help` liste tous les réglages de vitesse et de mémoire que `--run` accepte (fils, contexte, lots du prompt, longueur
du brouillon…), et `--settings` les écrit en JSON : ils sont déclarés à un seul endroit ([ADR 0028](adr/0028-reglages-declares-et-choix-automatique.md)).
Ce qui n'est pas donné est laissé à LocalMind.

`--int8-experts` calcule les experts routés avec des produits entiers W4A8 (activations int8), plus rapides sur le
processeur mais qui ne sont pas l'arithmétique de l'entraînement : les sorties diffèrent. Une carte dont le pilote a les produits
scalaires entiers condensés les calcule de même ; avec toute autre, les experts restent en flottants. Les produits
flottants restent le réglage par défaut et la référence.

### Benchmark

```sh
build/localmind --benchmark <owner/name> [--level quick|thorough] [réglages]
```

mesure les réglages donnés (sans aucun, ce que LocalMind ferait) après la référence (processeur seul, sans prédiction
multi-tokens) avec un jeu fixe de prompts, et écrit du JSON : temps de chargement, tokens par seconde sur le prompt et en
génération (médiane, plus petite et plus grande des courses), délai du premier jeton, médiane et 95e centile des écarts entre jetons,
jetons par seconde d'une réponse entière, mémoire par domaine, taux de succès du cache d'experts, brouillons acceptés,
et l'endroit où les sorties s'écartent de celles de la référence ([ADR 0029](adr/0029-mesurer-les-configurations.md)).
Ctrl+C l'arrête. Sur la machine de développement, un benchmark rapide de Mistral 5 Nano prend environ cinq minutes.

Les résultats sont gardés dans le dossier de données de LocalMind avec ce sur quoi ils ont été mesurés : machine, pilotes des
GPU, révision du modèle, version de LocalMind et sa compilation. `--benchmark-results <owner/name>` les écrit et dit de chacun pourquoi il ne
vaut plus quand l'un d'eux a changé. Rien ne quitte la machine.

`--benchmark <owner/name> [réglages] --against <id>=<valeur>` compare deux configurations en courses appariées, A B puis B A, et
`--trace-overhead` mesure ce que coûte l'enregistrement d'une trace. Avec `--quality tests/data/quality/workload.json`, les deux sont
jugées sur ce qu'elles calculent, et non sur leur vitesse. Voir le [protocole](inference/mesures.md), les
[marges de qualité](inference/qualite.md) et les [rapports](inference/rapports.md).

`--benchmark <owner/name> --optimise` cherche les réglages les plus rapides, un à la fois, et ne garde une valeur que si elle
l'emporte au-delà de la dispersion des courses. Les chargements suivants appliquent ce choix, sous ce que vous fixez vous-même,
et seulement tant que la machine, les pilotes, le modèle et la version sont ceux de la mesure. Les réglages qui changent les
réponses ne sont jamais choisis à votre place.
La recherche essaie aussi HIP, CUDA, Metal ou Direct3D 12 quand LocalMind a été construit avec eux et qu'ils pilotent le GPU choisi.

La section Réglages de l'interface montre chaque réglage sur la partie de la machine qu'il touche (processeur, mémoire, GPU,
stockage), avec un dessin de ce qu'il fait, s'il peut changer les réponses, la valeur en usage et ce que la dernière recherche
en a mesuré, pertes comprises. Chacun est automatique ou choisi à la main, gardé par modèle ; revenir à l'automatique se fait en
un clic, et un choix qui demande un rechargement le dit. `--settings <owner/name>` écrit la même liste et
`--choose <owner/name> id=valeur` en fixe un.

La section Benchmark lance une mesure depuis l'interface, avec la durée attendue (une estimation, dite telle), l'avancement et un
bouton d'annulation. Ses graphiques comparent les configurations mesurées : vitesse de génération et de lecture du prompt avec la
dispersion des courses, mémoire, et effet de chaque réglage seul, pertes comprises, la référence et la configuration choisie étant
marquées. Chaque graphique a son tableau des mêmes valeurs, les résultats qui ne valent plus sont signalés, et deux mesures se
comparent ou s'exportent.

### Outils

L'interface peut proposer au modèle quelques fonctions intégrées, en lecture seule : la date et l'heure et, avec
`--tools-dir <dossier>`, la liste et la lecture de ce dossier (les liens ne sont pas suivis). Chaque appel attend que vous
l'approuviez ou le refusiez ; un appel refusé ne s'exécute jamais. Elles sont désactivées quand le serveur écoute au-delà de
la machine locale. Vos propres fonctions, écrites dans le panneau des outils, sont seulement affichées : un client de l'API
exécute les siennes.

```sh
build/localmind --tools-dir ~/notes
```

## API compatible OpenAI

Le modèle chargé est servi sur le même port, sous `/v1` :

```sh
build/localmind --headless --model mistralai/NemoChonk-Nano-95B-A7B-Preview   # ou charger un modèle dans l'interface
```
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:9002/v1", api_key="inutile")
for chunk in client.chat.completions.create(model="mistralai/NemoChonk-Nano-95B-A7B-Preview", stream=True,
                                            messages=[{"role": "user", "content": "Bonjour"}], reasoning_effort="low"):
    delta = chunk.choices[0].delta
    print(getattr(delta, "reasoning_content", None) or delta.content or "", end="")
```

<details>
<summary><b>Détails de l'API</b> : points d'accès, réglages, appel de fonctions, sécurité</summary>

- `GET /v1/models` : le modèle chargé. `POST /v1/chat/completions` : réponse entière ou flux (`stream`, `stream_options.include_usage`).
- Le raisonnement du modèle (`[THINK]`) est renvoyé à part, dans `reasoning_content` (message ou delta), jamais dans `content`.
- Réglages : `reasoning_effort` (`minimal` et `low` valent `low`, `medium` et `high` valent `high`, `xhigh` et `max` valent
  `max` ; absent : le défaut du modèle), `temperature`, `top_p`, `min_p` (hors de l'API d'OpenAI :
  `extra_body={"min_p": 0.01}` avec le client Python), `seed`, `max_tokens` ou `max_completion_tokens` (4 096 par défaut).
- `model` est le nom du modèle chargé (celui de `/v1/models`, ou sa dernière partie) ; un autre nom reçoit 404 plutôt
  qu'une réponse du mauvais modèle.
- Un client qui s'en va (ou dont la requête expire) interrompt la génération, même pendant la lecture du prompt : le
  serveur envoie un commentaire SSE (`: keep-alive`) ou une espace, toutes les 5 s au repos, pour s'en apercevoir.
- Appel de fonctions au format de Mistral : `tools` est écrit dans le prompt (`[AVAILABLE_TOOLS]`), les appels du modèle
  (`[TOOL_CALLS]nom[ARGS]{arguments}`) reviennent dans `tool_calls` (en flux : le nom une fois, puis les arguments par
  morceaux ; `finish_reason` vaut `tool_calls`), et les résultats repartent dans des messages `tool` (`[TOOL_RESULTS]`).
  Le modèle décide seul d'appeler une fonction : `tool_choice` vaut `auto` ou `none` (aucune fonction offerte), jamais une
  fonction imposée ; `strict: true` est refusé (400), les arguments n'étant pas contraints au schéma. Le format du prompt
  est comparé jeton à jeton à `mistral-common`.
- Un seul choix (`n = 1`) ; les réponses sont du texte, et les images sont données en URL `data:` dans des parties `image_url`. Avec Mistral 5 sur un GPU Vulkan, jusqu'à quatre demandes reçoivent leur réponse ensemble ; celles qui ont une image ou un `seed`, et tout autre modèle, passent chacune à leur tour.
- Sur la machine locale (le défaut), l'API est ouverte à ses clients mais pas aux pages web d'autres sites (en-tête
  `Origin`) ni aux noms qui pointeraient ici (en-tête `Host`). Avec `--address 0.0.0.0` (ou toute autre adresse que la
  machine locale) un jeton d'accès est exigé : `--api-token <jeton>` ou `LOCALMIND_API_TOKEN`, sinon LocalMind en invente
  un et l'affiche au démarrage. Le client le donne comme clé d'API (`Authorization: Bearer <jeton>`) ; un jeton absent ou
  faux reçoit 401. `--api-token` peut aussi protéger l'API sur la machine locale. Le jeton ne protège que `/v1` :
  l'interface reste sans authentification (voir plus haut), et l'API n'a ni TLS ni CORS (tunnel SSH ou proxy TLS pour
  sortir d'un réseau de confiance).
- `--mock-model <tekken.json>` sert un modèle scripté (le vrai tokenizer, des réponses fixes) pour essayer un client ou la
  CI sans les 59 Gio : `tools/check_openai_client.py` y fait tenir des conversations au client Python d'OpenAI.

</details>

## Tests

Les tests sont des scénarios du framework BDD de WebFront ; CTest en compte un par scénario et saute ceux dont la machine
n'a pas les moyens. `build/localmind_tests --list` les liste, `--exact "<titre>"` en lance un. Des contrôles s'ajoutent
quand leur variable d'environnement est donnée :

- `LOCALMIND_TEST_TEKKEN=<tekken.json>` : le tokenizer est comparé jeton à jeton aux ids de `mistral-common` (la CI le fait) ;
- `LOCALMIND_TEST_TEKKEN_DIR=<dossier>` : de même pour les versions v3 à v13, chacune lue dans `<version>/tekken.json` ;
- `LOCALMIND_TEST_SPM=<tokenizer.model.v3>` : de même pour le tokenizer SentencePiece de Mistral 7B Instruct v0.3 ;
- `LOCALMIND_TEST_SOFTWARE_GPU=1` : les produits Vulkan sont aussi comparés à ceux du CPU sur un rastériseur logiciel
  (lavapipe, avec `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`), ce que fait la CI sous Linux ;
- `LOCALMIND_TEST_MODEL=<owner/name>` : une course longue avec le vrai modèle (2 600 tokens par défaut, au-delà de
  `dsa.topk`, où l'indexeur de l'attention sparse intervient). `LOCALMIND_TEST_GPU=<index Vulkan>` (sinon le CPU) et
  `LOCALMIND_TEST_CONTEXT=<tokens>` la règlent ; elle vérifie la sélection de l'indexeur, le cache en FP8 et la réponse.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) : organisation du code, placement, moteur, feuille de route.
- [inference/](inference) : conception d'un moteur à plusieurs backends (CUDA, ROCm, Metal et d'autres), suivie dans les tickets.
- [adr/](adr) : les décisions d'architecture et leurs raisons.
- [spec/](spec) : spécifications du modèle tirées de l'implémentation de référence de Mistral (attention linéaire GDP,
  attention sparse, MXFP8, MTP).
- [AGENTS.md](../AGENTS.md) : comment contribuer.

## Licence

LocalMind est disponible sous la [licence publique de l'Union européenne 1.2](../LICENSE) (`SPDX-License-Identifier: EUPL-1.2`),
ou sous des conditions commerciales séparées : voir [LICENSING.md](../LICENSING.md) et
l'[ADR 0038](adr/0038-double-licence-eupl-ou-commerciale.md). Les versions jusqu'à la v0.2 restent sous Apache-2.0 OR CECILL-B.
Les contributions se font sur invitation ([CONTRIBUTING.md](../CONTRIBUTING.md)). Les poids des modèles ont la licence de leurs
auteurs.
