# 0134. Copier les experts attendus par les moteurs de copie, quand le pilote les montre

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète l'ADR [0125](0125-copier-d-avance-les-experts-probables-du-bloc-suivant.md)

## Contexte

Pendant que la carte calcule un bloc, elle copie déjà les experts que le suivant demandera probablement (ADR 0125), par des files de calcul séparées : ce pilote ne montrait aucune file de transfert.
Il en a pourtant deux, celles des moteurs de copie de la carte, et les montre quand `RADV_PERFTEST=transfer_queue` est dans l'environnement (RADV, Mesa 26.2.4).
Mesa annonce que `RADV_EXPERIMENTAL=transfer_queue` remplacera cette écriture : c'est celle que donne le README.

## Décision

- **Les copies de `Device::bringExperts` passent par une famille de files qui ne fait que transférer, s'il y en a une** ; sinon par une famille de calcul séparée, comme avant.
- **Avec ces moteurs, la place des experts attendus passe de 7/16 à 13/16 des experts d'un bloc.** Sans eux elle reste à 7/16 : la même augmentation y ralentit la lecture (947 à 886 jetons/s sur la prose, 925 à 870 sur le français).
- **LocalMind ne montre ces moteurs que si quelqu'un l'a demandé** (ajouté le 2027-01-02) : c'est le réglage `copyEngines`, ou `--copy-engines`, éteint par défaut. RADV lit son option quand
  une instance Vulkan est créée. LocalMind en crée donc une seconde, avec l'option, et retire celle-ci aussitôt : la première instance ne change pas, et aucun redémarrage n'est nécessaire.
  C'est fait au démarrage, avant le premier fil, car changer l'environnement pendant que d'autres le lisent n'est pas sûr ; et seulement si une carte peut cacher ces moteurs.
- **Le réglage n'est proposé que là où il agit** : une carte dédiée pilotée par RADV, dont la première instance ne montre pas ces moteurs et la seconde si. C'est essayé, pas déduit d'un nom ou d'une version.
- **Le mode banc d'essai en mesure le gain quand on le lui demande** et ne le retient jamais (comme l'ADR [0200](0200-proposer-les-reglages-qui-changent-les-reponses.md)). Il donne le temps de lecture d'un long
  prompt avec et sans, puis l'effet sur un échange type, et dit quand l'écart ne dépasse pas la variation des mesures.

Comme pour l'ADR 0125, seul change l'endroit où un expert est lu, jamais ce qui est calculé.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, avec `RADV_PERFTEST=transfer_queue` pour les deux versions, en alternance, une course par ligne, sur une machine occupée par ailleurs.

| Prompt | Lecture avant (jetons/s) | Lecture après | Génération avant | Génération après |
|---|---:|---:|---:|---:|
| Prose, 2 077 jetons | 939 | 1 016 | 46 | 46 |
| Français, 2 077 jetons | 966 | 1 024 | 52 | 53 |
| Code, 2 077 jetons | 929 | 1 000 | 52 | 49 |
| Prose, 11 439 jetons | 767 | 802 | 50 | 46 |

Les réponses sont les mêmes.

Le 2027-01-02, le banc d'essai lancé deux fois sur cette machine, occupée par ailleurs, niveau rapide, les autres réglages fixés :

| Course | Long prompt | Sans | Avec | Lecture | Échange type |
|---|---:|---:|---:|---:|---:|
| 1 | 6 478 jetons | 3,55 s | 3,23 s | +10 % | +2,0 % |
| 2 | 6 651 jetons | 3,72 s | 3,18 s | +17 % | +2,4 % |

Les deux mesures se suivent et n'alternent pas : sur une machine occupée, le gain annoncé varie d'une course à l'autre.

## Alternatives écartées

- **Poser la variable au démarrage de LocalMind, ou retenir ces moteurs après une recherche** : c'est une option d'essai du pilote, qui agirait sans que l'utilisateur l'ait demandée.
- **Annoncer un gain mesuré ailleurs** : il dépend de la carte, de son lien et de la mémoire.
- **13/16 partout** : plus lent sans les moteurs de copie, comme dit plus haut.

## Conséquences

- Le cache perd environ 190 emplacements de plus sur 6 240 quand ces moteurs servent, y compris pour la génération : elle a perdu 7 à 8 % sur deux des quatre textes. Les rendre au cache une fois le prompt lu reste à faire.
- D'autres pilotes montrent une file de transfert d'eux-mêmes, ceux de NVIDIA par exemple. Ils prendront ce chemin sans réglage ; la part de 13/16 n'y a pas été mesurée.
