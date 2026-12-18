# 0002. Modules C++23 et façade pour le code à en-têtes

- **Statut** : acceptée
- **Date** : 2026-12-18
- **Tickets et PR liés** : #1, #16

## Contexte

Le cœur de LocalMind (moteur, tokenizer, planificateur, protocole OpenAI) est écrit en modules nommés C++23 : les
dépendances entre sous-systèmes sont explicites, et les en-têtes tiers et standard ne sont lus que dans les fragments de
module globaux. WebFront, qui fournit l'interface, est en revanche une bibliothèque d'en-têtes que GCC 16 ne doit pas
analyser comme module.

## Décision

- Chaque sous-système du cœur est un module nommé (`lm.json`, `lm.engine`, …), compilé sans extensions du compilateur
  (`CMAKE_CXX_EXTENSIONS OFF`) pour que l'interface binaire d'un module soit la même pour toutes les unités.
- Une seule unité, `src/app/Api.cpp`, importe les modules et expose une interface à en-têtes (`Api.hpp`). `Main.cpp`, qui
  utilise WebFront, ne voit que cette façade, et tout y circule sous forme de texte JSON.
- Les compilateurs pris en charge sont ceux qui analysent les modules : GCC 16, Clang 20+ (celui de Homebrew sous macOS,
  Apple Clang n'en étant pas capable), MSVC 19.40+.

## Alternatives écartées

- **En-têtes classiques** : le temps de compilation et la visibilité des dépendances s'en ressentent ; le projet démarre sans code à migrer, donc sans raison de payer ce coût.
- **Analyser WebFront comme module** : GCC 16 ne le permet pas aujourd'hui ; la façade isole le problème en un seul endroit.

## Conséquences

La chaîne d'outils est exigeante (la CI installe GCC 16 et le Clang de Homebrew). Toute interface entre l'interface
graphique et le cœur passe par du JSON, ce qui ajoute une conversion mais garde le cœur testable sans WebFront.
