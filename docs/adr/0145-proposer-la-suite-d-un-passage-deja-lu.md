# 0145. Proposer la suite d'un passage déjà lu

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #408 ; complète l'[ADR 0111](0111-ne-proposer-que-ce-qui-sera-sans-doute-accepte.md) ; suit le principe du ticket #493

## Contexte

Avant chaque passe, le drafter propose jusqu'à trois jetons, que le tronc juge ensemble. Chaque proposition lui prend environ une milliseconde, et il se trompe d'autant plus qu'il est moins sûr.

Or une réponse reprend souvent ce qui a déjà été lu : le code à modifier, un nom, une phrase du document. Sur quatre réponses de 700 jetons, quand les quatre derniers jetons ont déjà été lus dans le même ordre, le jeton qui les suivait est le bon dans 78 % des cas en prose et en code, 90 % en français, 94 % dans une réécriture de code. Cela arrive à 10, 20, 42 et 92 % des places.

## Décision

- **Quand au moins quatre jetons se répètent, le moteur propose ce qui les suivait**, sans interroger le drafter. Il prend le passage le plus long, et le plus récent s'il y en a plusieurs.
- **Un jeton proposé pour quatre répétés, deux pour cinq, trois à partir de six** : la justesse passe d'environ trois sur quatre à neuf sur dix.
- **Le tronc juge toujours.** La proposition est faite avec une probabilité de 1 : la règle d'acceptation garde alors la distribution du tronc, et à température 0 les mêmes jetons.
- **Un réglage, `draftRepeats` (`--draft-repeats`), allumé par défaut.** L'optimiseur peut l'éteindre s'il mesure mieux sans.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, 700 jetons à température 0, une course chacune, en jetons/s. Les réponses sont les mêmes avec et sans.

| Texte | Tronc entier, éteint | Tronc entier, allumé | Par défaut, éteint | Par défaut, allumé |
|---|---:|---:|---:|---:|
| Prose | 82,0 | 83,1 | | |
| Code | 82,8 | 83,1 | | |
| Français | 84,5 | 89,9 | 62,0 | 66,1 |
| Réécriture de code | 98,2 | **115,3** | 73,7 | 78,2 |

L'écart sur la prose et le code est dans la variation d'une course à l'autre, de 1 à 2 %.

## Alternatives écartées

- **Partir de trois jetons répétés** : 64 à 87 % de justesse seulement, donc plus de passes perdues.
- **Partir de six** : 89 au lieu de 91 jetons/s en français, rien de mieux ailleurs.
- **Trois jetons dès quatre répétés** : rien de mieux sur les quatre textes, et plus de propositions refusées.
- **Un index des passages** : parcourir tout ce qui a été lu suffit, et rien n'est à tenir à jour quand le moteur revient en arrière.

## Conséquences

- Avec un tirage au hasard, une même graine ne donne plus la même réponse qu'avant ; sa distribution ne change pas.
- Il faut encore le drafter : c'est pour lui que le moteur garde de quoi revenir en arrière. S'en passer laisserait la place de ses poids à des experts.
- Une passe ne juge que trois propositions. Une réécriture en accepterait davantage.
