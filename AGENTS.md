# AGENTS.md

Ce fichier dit à un contributeur, humain ou outil d'assistance, comment travailler sur LocalMind. Le projet est présenté dans
[README.md](README.md) ; l'organisation du code est dans [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ; les raisons des choix
sont dans [docs/adr](docs/adr) ; les spécifications du modèle sont dans [docs/spec](docs/spec).

## Construire et tester

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure -j 4
```

- Il faut CMake ≥ 3.31, Ninja et un compilateur qui analyse les modules C++23 : GCC 16, Clang 20+ (celui de Homebrew sous
  macOS) ou MSVC 19.40+. Le SDK Vulkan est facultatif (`-DLOCALMIND_VULKAN=OFF` pour s'en passer).
- `-DLOCALMIND_HIP=ON` (Linux) ajoute le backend HIP des cartes AMD : il demande les en-têtes de HIP 7 (`libamdhip64-dev`), pas le runtime, qui est
  ouvert à l'exécution s'il est là (ADR 0060). `localmind --hip` dit ce qu'il montre.
- `-DLOCALMIND_CUDA=ON` (Linux, Windows) ajoute le backend CUDA des cartes NVIDIA : il demande le kit CUDA 12 ou 13 pour construire, et le pilote
  seul pour s'exécuter (ADR 0077). `localmind --cuda` dit ce qu'il montre.
- `-DLOCALMIND_NATIVE=OFF` retire `-march=native` : c'est ce que fait la CI, pour que les binaires ne dépendent pas du processeur du poste qui les a construits.
- WebFront est pris dans `../WebFront` s'il existe, sinon téléchargé. cppmcache sert de cache de compilation s'il est trouvé.
- Des contrôles s'ajoutent quand leur variable d'environnement est donnée : `LOCALMIND_TEST_TEKKEN=<tekken.json>` (le tokenizer
  contre `mistral-common`), `LOCALMIND_TEST_TEKKEN_DIR=<dossier>` (les versions v3 à v13, un `<version>/tekken.json` chacune), `LOCALMIND_TEST_SPM=<tokenizer.model.v3>` (SentencePiece) et `LOCALMIND_TEST_MODEL=<owner/name>` (une course longue avec le vrai modèle, qui pèse 59 Gio : à ne
  lancer que sur une machine qui l'a). Les scénarios qui en ont besoin sont sautés sans elles.
- Le moteur de Mistral 5 se teste sans le vrai modèle : `tests/TinyModel.hpp` écrit un checkpoint NemoChonk de quelques centaines
  de Kio aux poids aléatoires. Ses scénarios comparent les chemins du moteur entre eux, jamais une réponse à un texte attendu.
- La fenêtre native se vérifie à part, avec un écran et un moteur web : `build/localmind_window_check --mock-model <tekken.json>`
  (ou `--model <owner/name>`) l'ouvre, y tient une conversation, la redimensionne, la capture dans `window-check/` et la ferme.
  La CI le fait sur les trois systèmes (sous Linux avec `xvfb-run`). Sous macOS, `LOCALMIND_TEST_DISCREET_WINDOW=1` la rend
  invisible et laisse le clavier à qui utilise la machine : le runner local le demande.
- Aucun test ne doit exiger un GPU : sans périphérique Vulkan, ce qui en dépend est ignoré. `LOCALMIND_TEST_SOFTWARE_GPU=1` les fait
  tourner sur lavapipe (`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`, paquet `mesa-vulkan-drivers`) et échoue s'il n'en trouve pas ; la CI le fait sous Linux.

## Organisation

- `src/core/` : le cœur, en modules nommés C++23 (`lm.json`, `lm.engine`, …). Les en-têtes tiers et standard ne se trouvent que dans les fragments de module globaux.
- `src/app/Api.hpp` et `Api.cpp` : la façade, seule unité qui importe les modules et que du code à en-têtes peut appeler. `Main.cpp` (WebFront) ne voit qu'elle ; tout y circule en JSON. Voir l'ADR 0002.
- `ui/` : l'interface (HTML, CSS, JavaScript sans dépendance), embarquée dans l'exécutable.
- `tests/` : les tests, des scénarios du framework BDD de WebFront (`webfront::bdd`, ADR 0006), rangés par sujet ; `tests/data/` : les données de référence (ids de `mistral-common`).
- `tools/` : scripts de génération et de contrôle (Python).
- `.github/workflows/` : la CI.

## Écrire un test

Un test est un `Scenario` de `webfront::bdd`, dans le fichier de son sujet (`tests/*Tests.cpp`, enregistré dans `CMakeLists.txt`) :
un titre qui dit le comportement, un `given` qui pose la situation, un `then` qui dit ce qu'on en attend, et `expect(condition, "ce
qui est vérifié")` pour chaque contrôle. Le corps du scénario est un lambda sans capture. Un scénario qui a besoin de ce que la
machine n'a pas (un fichier, le vrai modèle, un GPU matériel) se saute avec `skip("raison")`. Un scénario se lance seul :
`build/localmind_tests --exact "<titre>"` (`--list` les liste). La documentation du framework est `docs/BDD.md` dans WebFront.

## Règles du code

- Chaque fichier source s'ouvre par l'en-tête de l'ADR 0007 : licence SPDX, `Author`, `Created` (date du jour pour un nouveau fichier), zone, `Role`, `Thread | Alloc` et `LLM`. Gardez ces lignes vraies quand vous modifiez un fichier ; la ligne `LLM` dit ce qu'il ne faut pas casser.
- Le chemin le plus simple du moteur (le processeur, un jeton à la fois) reste la **référence** : un chemin plus rapide se
  compare à lui, bit pour bit quand l'arithmétique est la même (ADR 0004). Ne le supprimez pas.
- Une optimisation dont le gain dépend du matériel garde la voie qu'elle remplace, laisse une mesure choisir quand elle est abordable, et a sa
  ligne dans [docs/inference/choix.md](docs/inference/choix.md) (ADR 0170).
- Un changement qui touche l'arithmétique d'un noyau, le format du prompt ou le tokenizer se vérifie contre la référence, pas à l'œil.
- Pas d'extensions de compilateur (`CMAKE_CXX_EXTENSIONS OFF`), pas d'en-tête propre au projet : tout est module.
- Le code doit se compiler avec GCC, Clang et MSVC : ne présumez pas d'un système (chemins, E/S directes, endianness).
- Les commentaires disent le pourquoi, pas le quoi. Le code et ses commentaires sont en anglais ; la documentation (`docs/`, ADR) est en français. Le `README.md` est en anglais britannique, traduit dans `docs/README.{fr,de,es}.md` : un changement de l'un se reporte dans les autres (ADR 0011).

## Licence

EUPL 1.2 (`LICENSE`), ou conditions commerciales par accord séparé (`LICENSING.md`, ADR 0038). Les contributions sont acceptées sur
invitation, sous l'accord de `CLA.md` (`CONTRIBUTING.md`) ; une dépendance doit être compatible avec l'EUPL et avec une
redistribution commerciale.

## Décisions d'architecture

Une décision qui se demande « pourquoi pas autrement ? » (outil, format, découpage en modules, compromis vitesse/exactitude,
règle de méthode) a son ADR en **français** dans `docs/adr`, sur le modèle de `0000-modele.md`. Ne réécrivez pas une ADR
acceptée : écrivez-en une qui la remplace. Voir [docs/adr/README.md](docs/adr/README.md).

## Git, pull requests, CI

- On travaille sur des branches et on propose les changements en pull request vers `develop` ; `main` ne reçoit que des fusions de `develop`.
- Un changement important se découpe en pull requests **empilées** (`gh stack`) : chacune se lit et se teste seule, et chacune est construite par la CI.
- Les messages de commit sont en anglais, à l'impératif, une ligne courte qui dit ce que le changement fait, puis un paragraphe qui dit pourquoi. Les pull requests et les tickets sont en anglais aussi.
- **Aucune attribution à un outil d'IA** nulle part : ni dans les commits (`Co-Authored-By`), ni dans les titres et descriptions de pull requests, ni dans les commentaires. Le contrôle « No AI Attribution » de la CI le refuse.
- Une pull request n'est fusionnée que quand toutes les vérifications de la CI sont vertes : construction et tests sur Linux (GCC 16), Windows (MSVC) et macOS (Clang), client OpenAI contre l'API, absence d'attribution.
- Quand GitHub ne donne aucun runner au job macOS d'une pull request pendant trois minutes, le Mac où son auteur a lancé
  `tools/macos-runner/install.sh` le prend, pour ses seules pull requests (ADR 0065). Son journal est dans `~/.localmind-runner/serve.log`.
- Ne poussez jamais directement sur `develop` ou `main`, et ne réécrivez pas l'historique d'une branche déjà fusionnée.

## Ne pas faire

- Ne pas télécharger ni supprimer de modèles sur la machine sans que la tâche le demande : ils pèsent des dizaines de gigaoctets.
- Ne pas ajouter de dépendance sans en discuter dans un ticket : le projet n'en a presque aucune, et c'est voulu.
