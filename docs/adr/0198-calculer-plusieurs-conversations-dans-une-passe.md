# 0198. Calculer plusieurs conversations dans une même passe

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #599 ; suite de l'ADR [0197](0197-tenir-plusieurs-conversations-sans-rien-prendre-a-une-seule.md) ; complète l'ADR [0118](0118-enregistrer-d-avance-les-passes-du-drafter.md)

## Contexte

L'essentiel d'une passe de génération est la lecture des poids du tronc, faite une fois pour tous ses jetons. Jusqu'ici, ces jetons étaient ceux d'une réponse et de ses
brouillons. Le moteur tient maintenant plusieurs conversations.

## Décision

**Une passe peut porter les jetons de plusieurs conversations** (`forwardTogether`). Les produits et les experts les prennent ensemble ; la récurrence et l'attention de chaque jeton
vont à l'état de sa conversation :

- l'état récurrent d'une conversation qui attend est amené de sa copie dans la mémoire de calcul, puis rangé, couche par couche ;
- l'attention lit et écrit les lignes de sa conversation ;
- revenir sur des jetons refusés échange deux copies, sans rien recopier.

**La passe suivante est enregistrée pendant le calcul** quand chaque conversation lit un jeton : elle est alors connue d'avance.

Quand la carte ne peut pas les prendre ensemble (mémoire de calcul trop petite, drafter sur le processeur, conversation plus longue que ses positions, normes arrondies autrement comme sous Metal), `forwardTogether` ne lit rien et
le dit : l'appelant les fait passer l'une après l'autre.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, moteurs de copie actifs, réponses de 200 jetons à des demandes différentes, une course par ligne, avec un essai jetable :

| Conversations | Brouillons | Jetons/s en tout | Durée d'une passe | Experts absents par jeton |
|---:|---:|---:|---:|---:|
| 1 | jusqu'à 3 | 86 | 17,8 ms | 14,0 |
| 2 | aucun | 118 | 17,0 ms | 13,9 |
| 2 | 1 | 107 | 24,9 ms | 13,5 |
| 3 | aucun | 150 | 20,0 ms | 13,4 |
| 4 | aucun | 161 | 24,8 ms | 17,8 |

La première ligne ne copie pas les passages répétés, ce que fait une génération ordinaire. Sans l'enregistrement d'avance : 114, 143 et 151 jetons/s pour deux, trois et quatre
conversations. Chaque réponse est celle que la conversation donne seule.

## Alternatives écartées

- **Un emplacement fixe par conversation dans la mémoire de travail** : il prendrait de la place aux experts même sans deuxième conversation (ADR 0197).
- **Garder les brouillons** : avec deux conversations, un brouillon chacune fait perdre 9 % du débit total.

## Conséquences

- Une conversation seule suit les mêmes programmes qu'avant.
- Chaque réponse va moins vite que si elle était seule : c'est le total qui augmente.
- Au plus huit jetons par passe, brouillons compris.
