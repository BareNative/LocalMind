# 0128. Donner aux tests le seuil des tuiles, et lancer les scénarios côte à côte

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #466

## Contexte

Le développement attend la CI des pull requests. Le 2026-12-28, le job macOS prenait de 1175 à 1561 s, dont 955 à 1286 s de tests ;
aucun autre job ne dépassait 501 s.

Un périphérique Vulkan chronomètre ses tuiles à l'ouverture (ADR 0076) : des produits de 48 Mio, répétés jusqu'à ce que les temps se
stabilisent. Un programme qui ouvre sa carte une fois le paie une fois. Les scénarios du GPU ouvrent souvent plusieurs
périphériques, jusqu'à une trentaine, chacun dans un processus à part. Un profil d'un scénario lent montre le processus en
attente dans le constructeur du périphérique. Le seuil donné par `LOCALMIND_TILES_FROM`, deux scénarios passent de 30,8 à 11,8 s et
de 29,9 à 4,7 s sur un M2.

Les scénarios s'exécutaient aussi un par un, sauf dans les jobs HIP et CUDA. Et les trois jobs Linux enregistraient leur cache de
compilation sous la même clé : le premier fini gardait le sien, les autres le perdaient.

## Décision

- **CTest donne le seuil** : chaque scénario reçoit `LOCALMIND_TILES_FROM=8`, le défaut du moteur (`Program::tilesFrom`). Le seuil
  choisit entre deux chemins qui donnent les mêmes bits : il ne change aucun résultat.
- **Un scénario garde la mesure** : il retire le seuil, laisse chaque adaptateur chronométrer ses tuiles, et compare les produits à
  ceux du processeur. CTest le lance seul (`RUN_SERIAL`) : à côté d'autres scénarios, ses temps ne veulent rien dire, et macOS a
  une fois interrompu sa mesure, trop longue pour une carte occupée (`ImpactingInteractivity`) ; le périphérique était perdu.
- **Quatre scénarios à la fois** dans tous les jobs, et de même sur lavapipe (`.github/scripts/test-lavapipe.sh`).
- **Un cache de compilation par job.**

Aucun scénario, contrôle ou système n'est retiré.

## Alternatives écartées

- **Garder la mesure en mémoire dans le moteur** : chaque scénario est un processus, et mesurerait encore une fois.
- **L'écrire sur le disque** : elle dépend du pilote et de l'état de la carte, et il faudrait savoir quand la refaire.
- **Ne plus tester le GPU sous macOS à chaque pull request** : c'est le seul job qui exécute MoltenVK, et le problème n'était pas là.
- **Répartir les scénarios sur plusieurs jobs macOS** : ces runners sont les plus rares, et la file est une part de l'attente.

## Conséquences

- Les tests prennent les tuiles à partir de 8 jetons quelle que soit la carte, y compris là où la mesure les aurait écartées :
  une course ne dépend plus d'un chronométrage.
- Un scénario lancé seul par `localmind_tests --exact` mesure comme le produit : c'est ainsi qu'on compare des vitesses. Les durées
  affichées sous CTest sont celles du seuil fixe et d'une machine partagée entre quatre scénarios.
- Un scénario ne doit pas supposer qu'il est seul sur la machine (port, dossier, durée).
- Si `Program::tilesFrom` change, la valeur de `CMakeLists.txt` doit suivre.
