# 0140. Décoder les poids d'un expert deux par deux

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète l'ADR [0128](0128-calculer-les-experts-d-un-prompt-par-les-matrices-cooperatives.md)

## Contexte

Les experts sont le premier poste de la carte pendant un prompt : 1,8 s sur 11 pour 11 439 jetons. Leur shader convertit chaque code E2M1 en BF16 à part, avec environ huit instructions par code.

## Décision

- **`grouped_coopmat` décode deux codes dans un même mot.** Un code E2M1, bits déplacés, est un nombre en demi-précision, à un facteur 2^14 près et sous-normaux compris : `unpackHalf2x16` en convertit deux d'un coup.
- La conversion rend aussi le facteur, une puissance de deux : les bits du résultat sont les mêmes. Le mettre dans l'échelle de la ligne ferait déborder les plus grandes.
- **Le shader demande que les sous-normaux des demi-précisions soient gardés** (`DenormPreserve`). Un appareil qui ne le promet pas garde l'ancien shader, celui de la référence.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, deux courses chacune, avec les moteurs de copie (ADR 0134), sur une machine occupée par ailleurs.

| Prompt | Lecture avant (jetons/s) | Lecture après |
|---|---:|---:|
| Prose, 11 439 jetons | 1 077 ; 1 077 | 1 095 ; 1 098 |
| Prose, 2 077 jetons | 1 128 ; 1 181 | 1 212 ; 1 190 |
| Français, 2 077 jetons | 1 111 ; 1 183 | 1 189 ; 1 189 |
| Code, 2 077 jetons | 1 135 ; 1 176 | 1 207 ; 1 209 |

Les réponses sont les mêmes. Les prompts courts ont été mesurés avec le facteur dans l'échelle ; seul le prompt long l'a été de nouveau ensuite.

## Alternatives écartées

- **Une table partagée des 256 paires de codes** : 4 % plus lent, ses lectures coûtent plus que le calcul.
- **Décoder un expert une fois pour quatre travaux**, soit 64 jetons : aucun gain, pour un shader plus long.

## Conséquences

- Une carte à matrices coopératives qui ne garde pas les sous-normaux calcule les experts d'un prompt plus lentement qu'avant.
