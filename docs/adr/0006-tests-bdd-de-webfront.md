# 0006. Tests écrits avec le framework BDD de WebFront

- **Statut** : acceptée
- **Date** : 2026-12-18
- **Tickets et PR liés** : #16

## Contexte

Les tests tenaient dans un seul `tests/Tests.cpp` : une fonction `main` de 600 lignes, sans framework, qui affichait chaque
échec et dont le code de sortie disait seul le résultat. CTest ne voyait qu'un test, qui échouait ou non en bloc ; un test qui
dépend d'une variable d'environnement (le vrai `tekken.json`, le vrai modèle) était silencieusement sauté. WebFront, dont
LocalMind dépend déjà, publie `webfront::bdd`, un framework de tests par comportements, en-têtes seuls, avec une fonction CMake
qui enregistre un cas CTest par scénario (`docs/BDD.md` de WebFront).

## Décision

Les tests sont des **scénarios** de `webfront::bdd` (`Scenario`, `given`, `when`, `then`), répartis par sujet :
`CoreTests.cpp`, `TokenizerTests.cpp`, `KernelTests.cpp`, `OpenAiTests.cpp`, `ModelTests.cpp`, avec `Main.cpp` pour le
lanceur et `Support.hpp` pour ce qu'ils partagent. `webfront_bdd_discover_tests` donne à CTest un cas par scénario, préfixé
`LocalMind.`.

- Un scénario dit une situation (`given`) et ce qu'on en attend (`then`) ; son titre dit le comportement.
- `expect(condition, "ce qui est vérifié")` garde le message des anciens contrôles dans le rapport d'échec.
- Un scénario qui a besoin de ce que la machine n'a pas (`LOCALMIND_TEST_TEKKEN`, `LOCALMIND_TEST_MODEL`, un GPU matériel)
  se **saute** (`skip`) : CTest l'affiche comme sauté au lieu de le compter comme réussi.
- Un nouveau comportement s'ajoute en scénario ; un test ne dépend pas d'un autre.

## Alternatives écartées

- **Catch2 ou GoogleTest** : une dépendance de plus, alors que WebFront en fournit une, déjà dans la construction, et que le
  même style de test sert aux deux projets.
- **Garder `Tests.cpp`** : pas de cas par comportement dans CTest, pas de filtre, pas de rapport JUnit.

## Conséquences

La construction des tests dépend de WebFront (`WebFront::Bdd`), comme l'application. Les scénarios se lancent un à un
(`build/localmind_tests --exact "<titre>"`, `--list`) et la CI sait produire un rapport JUnit. Les scénarios sont des fonctions
sans capture : leur état passe par des variables locales.
