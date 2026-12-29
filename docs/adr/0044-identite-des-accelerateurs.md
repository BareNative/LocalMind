# 0044. Identifier les accélérateurs sans réunir ce qui est incertain

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #194, #196

## Contexte

Une carte peut être montrée par le noyau et par un ou plusieurs pilotes Vulkan. Le moteur la désigne par son indice Vulkan,
qui ne vaut que pour une session, et la façade retrouvait la carte choisie par son nom, que deux cartes identiques partagent.
Compter deux vues comme deux mémoires ferait accepter un plan qui ne tient pas ; réunir deux cartes en cacherait une.

L'UUID d'un adaptateur Vulkan est choisi par son pilote, le LUID de Windows change à chaque démarrage, et l'adresse PCI
n'est pas toujours connue.

## Décision

Nous gardons chaque vue telle qu'une API la donne (`lm.hw`, `View`) et nous les rangeons en accélérateurs et en domaines
mémoire par une fonction pure (`catalogue`).

- Une adresse PCI complète est un emplacement : la même réunit deux vues, deux différentes les séparent. Une partition
  d'une carte est un accélérateur à part, qui ne s'utilise pas en même temps que la carte entière.
- Sans adresse, un UUID ou un LUID partagé ne réunit deux vues que si elles viennent de deux pilotes (ou API) différents.
  Deux adaptateurs montrés par un même pilote sont deux adaptateurs.
- Quand rien ne réunit ni ne sépare deux vues, les deux sont gardées et notées comme peut-être la même carte (`mayBe`) :
  elles ne sont jamais utilisées ensemble.
- La mémoire d'un accélérateur est la plus grande que ses vues annoncent, jamais leur somme. Un adaptateur intégré puise
  dans le domaine `host`, sauf réserve du micrologiciel plus grande que la mémoire vue par le système.
- L'identifiant qui dure est l'adresse PCI, à défaut l'UUID. Un réglage enregistré comme indice Vulkan est traduit à
  chaque session.

## Alternatives écartées

- **L'UUID seul** : deux pilotes d'une même carte en donnent deux, et certains pilotes donnent le même à deux cartes.
- **Le fabricant et le modèle** : ils réunissent deux cartes identiques.
- **Une bibliothèque de topologie (hwloc)** : une dépendance de plus, qui ne connaît pas les vues de Vulkan.

## Conséquences

Sans adresse PCI, deux pilotes d'une même carte restent deux entrées : la carte est comptée une fois, au prix de ne pas
pouvoir l'utiliser avec une autre carte du même modèle montrée par l'autre pilote. Les partitions sont décrites par le
modèle mais aucune sonde ne les énumère encore.
