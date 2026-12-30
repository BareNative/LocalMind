# 0140. Décoder les poids d'un expert deux par deux

- **Statut** : remplacée par [0164](0164-decoder-les-experts-d-un-prompt-par-quatre.md)
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète l'ADR [0128](0128-calculer-les-experts-d-un-prompt-par-les-matrices-cooperatives.md)

## Contexte

Les experts sont le premier poste de la carte pendant un prompt : 1,8 s sur 11 pour 11 439 jetons. Leur shader convertit chaque code E2M1 en BF16 à part, avec environ huit instructions par code.

## Décision

- **`grouped_coopmat` décode deux codes dans un même mot.** Un code E2M1, bits déplacés, est un nombre en demi-précision, à un facteur 2^14 près et sous-normaux compris : `unpackHalf2x16` en convertit deux d'un coup.
- La conversion rend aussi le facteur, une puissance de deux : les bits du résultat sont les mêmes. Le mettre dans l'échelle de la ligne ferait déborder les plus grandes.
- **Le shader demande que les sous-normaux des demi-précisions soient gardés** (`DenormPreserve`). Un appareil qui ne le promet pas garde les matrices coopératives, un code à la fois : le même source, compilé sans `PAIRS`.
- **Le moteur mesure les deux au chargement et garde le plus rapide** (réglage `pairedExperts`, `--paired-experts auto|on|off`) : neuf fois 256 travaux d'experts différents par chaque voie, en alternance, soit environ 0,1 s. Rien n'est supposé d'une carte d'après son nom ou ce qu'elle déclare.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, deux courses chacune, avec les moteurs de copie (ADR 0134), sur une machine occupée par ailleurs.

| Prompt | Lecture avant (jetons/s) | Lecture après |
|---|---:|---:|
| Prose, 11 439 jetons | 1 077 ; 1 077 | 1 095 ; 1 098 |
| Prose, 2 077 jetons | 1 128 ; 1 181 | 1 212 ; 1 190 |
| Français, 2 077 jetons | 1 111 ; 1 183 | 1 189 ; 1 189 |
| Code, 2 077 jetons | 1 135 ; 1 176 | 1 207 ; 1 209 |

Les réponses sont les mêmes. Les prompts courts ont été mesurés avec le facteur dans l'échelle ; seul le prompt long l'a été de nouveau ensuite.

Au chargement, la mesure donne 4,83 et 4,86 ms par paires contre 4,95 et 4,93 ms un par un : les paires sont gardées. L'écart est mince ici.
Avec un shader ralenti exprès, qui tient lieu d'une carte où les paires coûtent plus, elle donne 6,62 ms contre 5,00 : le moteur décode un par un et lit le prompt long à 1 088 jetons/s, contre 916 quand les paires sont imposées. Aucune autre carte n'a été essayée.

## Alternatives écartées

- **Laisser le choix à la recherche automatique des réglages** (ADR 0032) : ses prompts sont courts, et le même ralentissement n'y change la lecture que de 2,6 %, à peine plus que son seuil de 2 %. De plus, elle ne tourne que si on la demande.
- **Une table partagée des 256 paires de codes** : 4 % plus lent, ses lectures coûtent plus que le calcul.
- **Décoder un expert une fois pour quatre travaux**, soit 64 jetons : aucun gain, pour un shader plus long.

## Conséquences

- Une carte où les paires sont plus lentes, ou impossibles, calcule les experts d'un prompt comme avant.
- Le shader existe en deux binaires, dont un test compare les bits.
