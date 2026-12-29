# 0120. Proposer d'arrondir sur un octet les matrices BF16 de la carte

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #408 ; juge selon l'[ADR 0106](0106-aussi-bon-que-strata.md), prolonge l'[ADR 0118](0118-enregistrer-d-avance-les-passes-du-drafter.md)

## Contexte

Le checkpoint garde en BF16 la tête et les matrices d'attention, celles qui n'ont pas d'échelles FP8 : 7,3 Go sur la carte pour Mistral 5 Nano avec le reste du tronc. Chaque passe les relit en entier, et la
place qu'elles prennent est celle d'experts qu'il faut alors lire à travers le lien. Tous les gains précédents gardaient les mêmes bits ; ceux qui restent dans cette voie se comptent en dixièmes de
milliseconde, quand Strata, qui lit sa propre conversion du modèle, génère à environ 75 jetons/s.

## Décision

- **Un réglage, `wholeTrunk` (`--whole-trunk on`), éteint par défaut.** Les réponses changent : c'est à qui s'en sert de le choisir. L'optimiseur ne l'essaie pas de lui-même.
- **Des entiers de −127 à 127, une puissance de deux pour 32 poids.** C'est la disposition du FP8 déjà en place : un octet par poids, puis un exposant par bloc. BF16 représente exactement chaque valeur ; les
  produits sont donc ceux de BF16 sur ces valeurs, et se vérifient **bit pour bit** contre lui.
- **Seule la copie de la carte est arrondie.** L'hôte garde le BF16 du checkpoint : le chemin du processeur reste la référence ([ADR 0004](0004-chemin-de-reference-et-egalite-binaire.md)).
- **Vulkan seulement.** Les shaders du FP8 servent aussi à ce format, par une constante de spécialisation. Les autres périphériques gardent BF16, sans erreur.
- **Les matrices coopératives convertissent ces poids une fois pour 64 jetons**, au lieu de 32 : la conversion coûte plus que la lecture.

## Mesures

Mistral 5 Nano, Radeon AI PRO R9700, prompts de 2 077 jetons, 256 jetons à température 0, en jetons/s. Le réglage change le texte généré : les deux colonnes d'une ligne ne font donc pas exactement le même travail.

| Texte | Sans drafter, éteint | Sans drafter, allumé | Avec drafter, éteint | Avec drafter, allumé |
|---|---:|---:|---:|---:|
| Français | 44,9 ; 45,0 | 57,1 ; 58,0 | 51,3 ; 51,4 | **68,1 ; 68,6** |
| Prose | 45,0 ; 44,9 | 58,2 ; 58,6 | 54,5 ; 55,1 | **61,2 ; 63,0** |
| Code | 44,6 ; 44,8 | 57,7 ; 57,8 | 53,7 ; 52,3 | **67,2 ; 66,4** |
| Lecture, les trois | 250 à 268 | 228 à 245 | 239 à 252 | 219 à 231 |

Les matrices prennent 4,4 Go au lieu de 7,3 sur la carte, qui garde 7 644 experts au lieu de 6 785 avec le drafter, 8 216 au lieu de 7 359 sans lui.

**Justesse**, par la méthode de l'ADR 0106, sur les six prompts et les 24 questions, face à Strata 0.2.38 :

| | Strata | BF16 | FP8 (écarté) | Entiers | Permis |
|---|---:|---:|---:|---:|---:|
| Regret moyen (nat par jeton) | 0,0082 | 0,0071 | 0,0078 | 0,0065 | |
| Écart avec Strata | | −0,0011 [−0,0036 ; 0,0013] | −0,0004 [−0,0031 ; 0,0026] | −0,0017 [−0,0043 ; 0,0013] | 0,002 |
| Jetons que le juge aurait choisis | 97,0 % | 96,9 % | 97,1 % | 97,1 % | −1 point |
| Questions réussies, sur 24 | 22 | 22 | 22 | 22 | −1 |

Le juge était ici Vulkan avec les poids BF16, qui répond en quelques minutes, et non le processeur, qui demande des heures. L'outil rend donc `undecided`, pour cette seule raison : un verdict au sens de l'ADR 0106
reste à prononcer avant de changer la valeur par défaut. Les réponses jugées viennent de la version à 32 jetons par conversion ; celle à 64 donne les mêmes textes sur les trois prompts du tableau.

## Alternatives écartées

- **Le FP8 (E4M3) pour ces matrices** : même place et même vitesse, mais trois bits de mantisse ; l'arrondi est plusieurs fois plus grossier, et l'intervalle du regret dépasse la marge.
- **Une échelle quelconque par bloc**, comme Q8_0 : un arrondi un peu plus fin, mais une valeur que BF16 ne représente plus, donc plus de référence au bit près.
- **Arrondir la tête seule** : 48 au lieu de 45 jetons/s sans le drafter ; l'essentiel vient des matrices d'attention.
- **Tasser BF16 sur 12 bits** : moins de place gagnée, un décodage de plus, et des réponses qui changent aussi.

## Conséquences

- La lecture du prompt perd 5 à 14 %, la conversion restant plus chère que la lecture directe de BF16.
- Un groupe de 64 jetons incomplet lit des places vides et écarte leurs sommes ; la mémoire de travail finit par quelques flottants que personne n'adresse.
- Un pilote sans matrices coopératives `int8` de 16 × 16 lit ces matrices par tuiles ; celles de BF16 et de FP8 gardent leurs produits.
