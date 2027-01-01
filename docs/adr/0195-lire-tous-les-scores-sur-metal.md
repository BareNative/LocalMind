# 0195. Lire tous les scores sur Metal

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #593 ; précise l'[ADR 0187](0187-ne-lire-que-les-scores-des-jetons-possibles.md)

## Contexte

Par Vulkan, la carte dresse la liste des scores proches du meilleur, et l'hôte ne lit qu'elle (ADR 0187). Cette ADR laissait l'étape à écrire
pour Metal. Son gain vient de la copie des scores, qui passe par le bus sur une carte séparée. Une puce Apple partage sa mémoire avec l'hôte.

## Décision

**Metal garde la lecture de tous les scores** : `shortlists()` y reste faux. L'étape n'est pas écrite.

## Mesures

Apple M2, 16 Go, Mistral 5 Nano, réglages par défaut, 32 jetons, une course par température, chronomètres posés dans le moteur autour des
deux gestes de l'hôte :

| Par jeton | Température 0 | Température 1 |
|---|---:|---:|
| Copie des scores d'un vocabulaire par l'hôte | 0,06 ms | 0,04 ms |
| Choix du jeton | 0,02 ms | 0,14 ms |
| Le jeton entier | 340 ms | 320 ms |

La copie faite par la puce, mesurée seule, prend 0,01 à 0,02 ms. Le tout fait moins de 0,1 % du temps d'un jeton, et une liste n'en
supprimerait qu'une partie.

## Alternatives écartées

- **Écrire l'étape pour que Metal fasse comme Vulkan** : un noyau de plus à garder juste, sans gain mesurable.

## Conséquences

- À reprendre si une puce Apple descend vers 20 ms par jeton : les mêmes 0,2 ms en feraient 1 %. Une puce dont la mémoire contient tous les
  experts pourrait s'en approcher ; aucune n'a été mesurée.
- HIP et CUDA pilotent des cartes séparées : cette mesure ne dit rien d'elles.
