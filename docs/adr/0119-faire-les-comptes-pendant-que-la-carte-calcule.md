# 0119. Faire les comptes d'une passe pendant que la carte calcule la tête

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #408 ; prolonge les ADR 0112, 0113 et 0118

## Contexte

Entre deux programmes, la carte attendait l'hôte. Sur une itération de 33,5 ms avec le drafter, mesurée avant cette décision : 0,33 ms pour copier les experts gardés, 0,33 pour tirer un jeton et
l'envoyer, 0,20 pour écrire la table des experts, 0,14 pour recopier les logits, 0,13 pour préparer l'entrée de la tête. S'y ajoutaient en moyenne 0,9 ms pour composer et envoyer la passe, surtout
quand un jeton venait d'être refusé.

## Décision

- **La tête part dès que le dernier bloc est fini.** L'hôte tient ensuite les comptes de la passe : caches d'attention, usages, admissions. Cela vaut aussi pour un jeton sans le drafter.
- **Les copies des experts gardés partent sans qu'on les attende**, dans un tampon de commandes à elles. Les programmes qui suivent sur la file commencent par une barrière ; tout autre travail
  demandé par l'hôte attend la fin des copies. Quand un expert évincé revient dans l'arène, on attend comme avant.
- **La table des experts se lit d'un trait** : l'arène tient à jour la place de chaque expert lisible, au lieu de la chercher à chaque fois.
- **Le jeton le plus probable se cherche par 32 valeurs à la fois**, avec le même résultat que `std::max_element`. Les logits d'une passe gardent leurs tampons.
- **On enregistre aussi d'avance les passes qui suivent un refus du dernier jeton**, après celles de l'ADR 0118. Le périphérique a donc sept places.

## Mesures

Mistral 5 Nano, Radeon AI PRO R9700, Vulkan, réglages par défaut, prompts de 2 077 jetons, 256 jetons à température 0, en jetons/s. Deux courses de chaque, prises à des moments différents ; « Avant » est
la mesure de l'ADR 0118. Les textes sont les mêmes.

| Texte | Sans drafter, avant | Sans drafter, après | Avec drafter, avant | Avec drafter, après |
|---|---:|---:|---:|---:|
| Français | 44,1 ; 44,1 | 45,1 ; 45,0 | 49,3 ; 48,9 | 51,7 ; 51,4 |
| Prose | 44,5 ; 44,4 | 45,0 ; 45,0 | 53,5 ; 52,5 | 55,4 ; 55,4 |
| Code | 44,0 ; 44,3 | 44,8 ; 44,6 | 50,7 ; 50,4 | 52,9 ; 52,5 |

Avec le drafter, 129 à 156 passes sur 146 à 168 sont enregistrées d'avance, contre 112 à 132.

## Alternatives écartées

- **Calculer les lignes du cache du drafter dans le programme de la tête** : un aller-retour de 0,26 ms en moins sur le papier, aucun gain mesuré.
- **Un vocabulaire plus court pour le drafter** (32 768 ou 16 384 jetons au lieu de 65 536) : les essais coûtent moins, mais sont plus souvent refusés ; de 49,4 à 53,2 jetons/s, au mieux autant.
- **D'autres seuils pour proposer** (0,5 et 0,7 ; 0,4 et 0,5 ; 0,6 et 0,75, au lieu de 0,6 et 0,9) : pareil ou plus lent.

## Conséquences

- Le temps compté pour la tête (`headSeconds`) est celui que l'hôte l'attend, plus celui de la carte.
- Les copies gardées et la tête se suivent sur la file ; un défaut des copies n'est vu qu'à l'attente suivante.
- HIP, CUDA, Metal et Direct3D 12 profitent du recouvrement de la tête, pas du reste : ils n'enregistrent pas d'avance et ne gardent pas ce qu'ils lisent.
