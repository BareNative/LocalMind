# 0193. Donner un pipeline à chaque sous-passe de l'attention creuse

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #403, #503, #505 ; prolonge l'ADR [0166](0166-calculer-l-attention-eparse-par-quatre-tetes.md)

## Contexte

L'attention creuse est l'étape la plus longue d'un long prompt (ADR [0188](0188-chronometrer-chaque-etape-sur-demande.md)). D'après les statistiques de RADV, c'est aussi le seul des 174 pipelines de Mistral 5 Nano qui déborde de ses registres : il en demande plus de 256, en range 84 en mémoire, et n'a que 4 sous-groupes par unité de calcul.

Ses quatre calculs (logits, poids, valeurs pour une tête ou pour quatre) étaient les branches d'un même pipeline. Tous avaient donc les registres du plus gourmand, les valeurs pour quatre têtes, qui gardait 32 positions avec leurs poids.

## Décision

- **Chaque sous-passe a son pipeline**, choisi par une constante de spécialisation.
- **Les valeurs pour quatre têtes sont sommées quatre positions à la fois.** Les codes restent lus par 32, puisque c'est leur lecture qu'on attend ; les poids et les échelles viennent de la mémoire partagée au moment de servir.
- **Les logits lisent 16 mots de codes à la fois au lieu de 32.**
- **L'ancienne forme des logits et des valeurs reste disponible**, et le chargement du modèle chronomètre les deux formes sur 64 jetons (ADR [0170](0170-choisir-chaque-optimisation-selon-le-materiel.md)). `LOCALMIND_FEW_REGISTERS=0` ou `1` impose l'une ou l'autre ; le résultat est dans `attentionHoldsFewer` et `attentionMeasured`.
- **L'ordre des sommes est le même, donc les bits aussi.**

## Mesures

Radeon AI PRO R9700 (RADV, Mesa 26.2.4), Mistral 5 Nano, prompt de 11 439 jetons. Temps des lots de 256 jetons sur 2 048 positions, en millisecondes par programme du tronc, à l'horloge de la carte, deux courses au moins de chaque :

| Version | Logits | Poids | Valeurs | Ensemble |
|---|---:|---:|---:|---:|
| Avant | 2,42 | 0,38 | 2,38 | 5,17 |
| Pipelines séparés, valeurs par 8 | 2,48 | 0,30 | 1,74 | 4,52 |
| et logits par 16 mots | 2,26 | 0,30 | 1,74 | 4,31 |
| et valeurs par 4 (retenu) | 2,27 | 0,30 | 1,66 | 4,22 |

Sur 84 programmes, cela fait environ 0,08 s. Le prompt entier, avec l'une puis l'autre forme imposée, en alternance : 5,32 et 5,32 s avec peu de registres, 5,40 et 5,51 s avec l'ancienne forme. Deux courses de chaque disent le sens du gain, pas sa valeur exacte. Aucune autre carte n'a été essayée : c'est pourquoi le chargement mesure.

D'après RADV, les valeurs pour quatre têtes occupent 156 registres au lieu de 256, sans débordement, et 8 sous-groupes par unité de calcul au lieu de 4. L'ancienne forme, gardée, déborde toujours.

## Alternatives écartées

- **Séparer les pipelines sans toucher aux sommes** : aucun gain mesurable sur la durée d'un prompt, les valeurs pour quatre têtes débordent encore.
- **Lire 16 positions à la fois au lieu de 32 pour quatre têtes** : 1,72 à 1,74 ms, pas mieux.

## Conséquences

- Cinq pipelines de plus à créer, chacun en deux variantes.
- Une mesure de plus au chargement.
