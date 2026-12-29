# 0072. Parler à Metal depuis C++, par le périphérique à flux écrit pour HIP

- **Statut** : proposée
- **Date** : 2026-12-23
- **Tickets et PR liés** : #200, #194

## Contexte

Sur un Mac, LocalMind calcule par Vulkan, donc par MoltenVK, qui traduit les shaders et n'expose ni les adresses, ni les
opérations tensorielles de Metal 4. #200 demande un backend Metal facultatif, qualifié sans MLX.

Le périphérique HIP ([ADR 0060](0060-ouvrir-le-runtime-hip-a-l-execution.md)) ne demande à son API que de la mémoire par adresse, des
flux ordonnés, des événements et des noyaux par nom. Metal 3 donne tout cela : l'adresse d'un tampon se lit et se range dans une
structure, une file exécute dans l'ordre, un événement ordonne deux files.

## Décision

- Le périphérique de HIP devient **commun** (`ComputeStreams.cpp`), au-dessus d'un contexte abstrait, `lm.streams`. HIP et Metal
  fournissent chacun un contexte et des noyaux de mêmes noms.
- Metal est appelé par le **runtime Objective-C, depuis C++** : ni fichier `.mm`, ni en-tête tiers. WebFront fait de même.
- Les noyaux (`metal/*.metal`) sont embarqués en texte et **compilés par Metal à l'exécution**, sans mathématiques rapides ni fusion :
  la construction ne demande ni Xcode, ni sa chaîne Metal.
- Une adresse de la carte porte son bit de poids fort à 1 dans le programme, et le contexte l'ôte en la donnant aux noyaux : elle
  ne peut pas être prise pour une adresse de l'hôte.
- Il faut une puce Apple (famille 7, M1) et macOS 15, pour les ensembles de résidence et le contrôle des fusions. Ailleurs, le
  module donne la raison et rien ne calcule.
- Le backend est construit par défaut sous macOS (`-DLOCALMIND_METAL=OFF` l'ôte) : ses bibliothèques font partie du système.

## Alternatives écartées

- **metal-cpp** : les en-têtes d'Apple seraient une dépendance de plus pour une trentaine d'appels.
- **Un fichier Objective-C++** : CMake n'analyse pas les modules C++ dans ce langage ; il aurait fallu un en-tête propre au projet.
- **Un périphérique Metal écrit à part** : un millier de lignes de plus à tenir égales (tickets, programmes, cache d'experts).
- **Traduire les shaders Vulkan** (SPIRV-Cross) : c'est ce que fait déjà MoltenVK.

## Conséquences

Un changement du périphérique à flux touche HIP et Metal. La CI de Linux compile le contexte HIP sans carte, et celle de macOS
exécute les noyaux Metal. Le premier usage compile les noyaux ; macOS garde ensuite le résultat.
