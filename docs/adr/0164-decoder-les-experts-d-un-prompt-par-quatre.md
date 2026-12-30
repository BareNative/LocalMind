# 0164. Décoder les experts d'un prompt par quatre et lire plusieurs tours d'avance

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403, #493 ; remplace l'ADR [0140](0140-decoder-les-poids-d-un-expert-deux-par-deux.md), complète l'ADR [0163](0163-lire-les-poids-et-les-entrees-par-lignes-de-cache-entieres.md)

## Contexte

Après l'ADR 0163, les experts sont le premier poste de la carte pendant un prompt : 1,88 s sur 6,5 pour 11 439 jetons.
Chaque groupe de travail lit 32 colonnes, attend, les décode en BF16 dans la mémoire partagée, puis multiplie. Il attend donc à chaque tour.

## Décision

- **`grouped_coopmat` lit quatre tours d'avance dans ses registres** (`AHEAD`), puis les calcule. Il n'attend qu'une fois pour quatre. Un expert dont les tailles ne sont pas multiples de 128 colonnes en lit deux ou un.
- **Il décode quatre poids dans un même mot.** Un code E2M1, bits déplacés, est un code E4M3, à un facteur 2^6 près et sous-normaux compris. La matrice est chargée en E4M3 puis convertie en BF16, comme celles des produits FP8 : toute carte qui a ces produits sait donc le faire. Le facteur, une puissance de deux, est rendu aux sommes.
- **Les résultats passent par la mémoire partagée une matrice après l'autre**, soit 1 Kio au lieu de 4.
- L'ordre des sommes ne change pas, ni les bits.
- **Ce décodage remplace celui par paires** de l'ADR 0140, qui exigeait de la carte qu'elle garde les sous-normaux des demi-précisions.
- **Le moteur mesure toujours les deux voies au chargement et garde la plus rapide** : celle-ci, ou un code à la fois et un tour à la fois. Le réglage garde son nom, `pairedExperts` (`--paired-experts auto|on|off`), pour que les réglages déjà enregistrés restent valables.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, les deux versions en alternance, deux courses chacune, 64 jetons générés. Les réponses sont les mêmes.

| Prompt | Lecture avant (jetons/s) | Lecture après |
|---|---:|---:|
| Prose, 11 439 jetons | 1 490 ; 1 489 | 1 603 ; 1 600 |
| Prose, 2 077 jetons | 1 206 ; 1 245 | 1 322 ; 1 292 |
| Code, 2 077 jetons | 1 201 ; 1 249 | 1 323 ; 1 319 |
| Français, 2 077 jetons | 1 160 ; 1 246 | 1 323 ; 1 379 |

Avec `--paired-experts off`, le prompt long se lit à 1 463 jetons/s (une course).

Temps de la carte dans ces produits, sur le prompt long, en ajoutant un changement à la fois à un prototype (une course par version) :

| Version | Secondes |
|---|---:|
| Avant | 1,88 |
| Résultats une matrice après l'autre | 1,75 |
| Et deux tours d'avance | 1,63 |
| Et quatre tours d'avance | 1,61 |
| Et huit tours d'avance | 1,57 |
| Quatre tours d'avance, quatre poids par mot | 1,36 |
| Huit tours d'avance, quatre poids par mot | 1,35 |

Aucune autre carte n'a été essayée.

## Alternatives écartées

- **Huit tours d'avance** : 0,01 s de mieux, pour deux fois plus de registres.
- **128 lignes par groupe de travail au lieu de 64** : 1,77 s ; 32 lignes : 1,63 s.
- **Décoder les poids de chaque matrice juste avant son produit**, dans 1 Kio de mémoire partagée au lieu de 4 : 1,86 s, les attentes de plus coûtent ce que la place rapporte.

## Conséquences

- Une carte qui ne garde pas les sous-normaux des demi-précisions peut maintenant décoder plusieurs poids à la fois.
- Les tests comparent les deux voies bit pour bit, avec et sans tours d'avance.
