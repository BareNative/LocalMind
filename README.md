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
| Inventaire matériel, télémétrie, sondes de débit (RAM, PCIe, SSD) | fonctionne sous Linux ; Windows et macOS écrits, pas encore compilés |
| Hugging Face : recherche, lecture d'un dépôt sans le télécharger, téléchargements reprenables | fonctionne |
| Planificateur de placement VRAM / RAM / SSD | fonctionne ; vitesses estimées à partir des débits |
| Tokenizer Tekken (v15) et format de conversation | fonctionne ; comparé jeton à jeton à `mistral-common` (tests/data, `tools/gen_tokenizer_reference.py`) |
| Moteur Mistral 5 Nano sur CPU (référence) | fonctionne : texte, raisonnement, émulation FP8 de l'entraînement |
| Moteur GPU Vulkan : tronc et tête en VRAM, cache d'experts rempli à la demande, experts absents calculés par le CPU | fonctionne sur Radeon (RADV) ; pas encore essayé sur NVIDIA, Intel ni Apple |
| Niveau SSD explicite (lecture directe), profil d'usage persistant, prédiction multi-tokens (MTP), image | à faire |
| Anciens modèles Mistral (denses) | détectés et planifiés, pas encore exécutés |

Mesuré sur la machine de développement (Ryzen 9 3900X, 96 Gio de DDR4, Radeon AI PRO R9700 32 Go, Linux, RADV),
Mistral 5 Nano, génération gloutonne de 400 tokens :

| Configuration | tokens/s |
| --- | --- |
| CPU seul (12 cœurs) | 3,8 |
| Tronc et tête sur le GPU, experts routés sur le CPU | 10,8 |
| Tronc, tête et cache de 6 680 experts (47 % du modèle) sur le GPU | 14,0 |

Avec 47 % des experts en cache, 91 % des lectures d'experts sont servies par le GPU.

## Construire

Prérequis : CMake ≥ 3.31, Ninja, un compilateur C++23 avec modules (GCC 16, Clang 20+, MSVC 19.40+), le SDK Vulkan
(facultatif : sondes et moteur GPU), `curl` dans le PATH (téléchargements), et pour la fenêtre native le moteur de la
plateforme (WebKitGTK 6.0 sous Linux, WebView2 sous Windows, WKWebView sous macOS).

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build
```

Deux contrôles s'ajoutent quand leur variable d'environnement est donnée :

- `LOCALMIND_TEST_TEKKEN=<tekken.json>` : le tokenizer est comparé jeton à jeton aux ids de `mistral-common` (la CI le fait) ;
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
ou donnez `--address 0.0.0.0 --allow-origin http://hôte:9002` (aucune authentification n'est fournie).

Les modèles sont cherchés dans le cache Hugging Face (`~/.cache/huggingface/hub`) et dans le dossier de LocalMind
(`--models <dossier>` ou `LOCALMIND_MODELS`). Un jeton `HF_TOKEN` est transmis pour les dépôts à accès restreint.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) : organisation du code, placement, moteur, feuille de route.
- [docs/spec/](docs/spec) : spécifications du modèle tirées de l'implémentation de référence de Mistral
  (attention linéaire GDP, attention sparse, MXFP8, MTP).
