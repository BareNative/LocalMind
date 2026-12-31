# 0173. Proposer d'arrondir sur six bits les matrices BF16 de la carte

- **Statut** : proposée
- **Date** : 2026-12-31
- **Tickets et PR liés** : #409, #403 ; prolonge l'[ADR 0120](0120-arrondir-sur-un-octet-les-matrices-bf16-de-la-carte.md) et l'[ADR 0152](0152-arrondir-par-defaut-les-matrices-bf16-de-la-carte.md), juge selon l'[ADR 0106](0106-aussi-bon-que-strata.md)

## Contexte

Une passe de génération de Mistral 5 Nano coûte environ 13 ms avant tout expert absent, et la carte en passe la plus grande partie à lire : 4,3 Go de tronc et 0,9 Go d'experts par jeton. À arithmétique égale, il ne reste que quelques pour cent à gagner. Lire moins d'octets est le seul grand levier.

## Décision

- **Un réglage, `sixBitTrunk` (`--six-bit-trunk on`), éteint par défaut.** Il demande `wholeTrunk` et concerne les mêmes matrices : requêtes, clés, valeurs et sorties de l'attention, et la tête. L'optimiseur ne l'essaie pas : il change les réponses.
- **Des entiers de −31 à 31, une échelle pour 32 poids**, sur un octet : quatre à sept fois une puissance de deux. BF16 représente exactement chaque poids arrondi, donc le processeur reste une référence pour ces produits.
- **L'échelle est choisie bloc par bloc** parmi quatorze, celle qui perd le moins : écrêter un grand poids peut mieux arrondir les autres.
- **Les quatre bits faibles de toutes les lignes, puis les deux bits forts, puis les échelles.** Chaque lecture reste alignée.
- **Vulkan seulement.** Les autres périphériques gardent un octet, ou BF16, sans erreur.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, moteurs de copie (ADR 0134), 256 jetons à température 0, réponses juste après le chargement, deux tours en alternance. Les réponses changent : les deux colonnes ne font pas exactement le même travail.

| Prompt | Huit bits (jetons/s) | Six bits |
|---|---:|---:|
| Prose, 2 077 jetons | 92,5 ; 92,0 | 99,3 ; 99,6 |
| Code, 2 077 jetons | 85,8 ; 87,5 | 95,3 ; 95,8 |
| Français, 2 077 jetons | 87,2 ; 87,0 | 101,4 ; 100,9 |
| Prose, 11 439 jetons | 73,5 ; 71,7 | 82,4 ; 82,4 |
| Code, 11 439 jetons | 92,8 ; 92,0 | 91,6 ; 91,2 |
| Français, 11 439 jetons | 96,0 ; 96,1 | 93,2 ; 93,3 |

Sans drafter, un jeton passe d'environ 14,7 à 13,3 ms (prose et code courts, deux tours). Le tronc prend 3,58 Go au lieu de 4,32, et la carte garde 7 762 experts au lieu de 7 541. Le chargement dure 3 s de plus. La lecture d'un prompt perd jusqu'à 5 %.

**Justesse**, sur les 60 textes du travail :

| | Strata 0.2.38 | Huit bits | Six bits | Permis |
|---|---:|---:|---:|---:|
| Regret moyen (nat par jeton) | 0,00786 | 0,00650 | 0,00738 | |
| Écart avec Strata | | −0,0014 [−0,0035 ; 0,0008] | −0,0005 [−0,0022 ; 0,0019] | 0,002 |
| Jetons que le juge aurait choisis | 96,8 % | 97,2 % | 97,3 % | −1 point |
| Questions justes, sur 54 | 51 | 53 | 53 | 1 de moins |

Les trois mesures tiennent dans les marges, celle du regret de justesse. Le juge est Vulkan avec les poids BF16, pas le processeur : au sens de l'ADR 0106, le verdict reste `undecided`. Les réponses et les notes de Strata et des huit bits sont celles du 30 décembre 2026.

Le dosage a été choisi sur les six prompts seuls, par la divergence moyenne avec les poids BF16 :

| Matrices et bits | Divergence moyenne | Même choix |
|---|---:|---:|
| Toutes sur huit bits (référence de comparaison) | 0,0193 | 95,6 % |
| **Toutes sur six bits** | **0,0219** | **94,3 %** |
| Requêtes, clés et valeurs sur cinq | 0,0230 | 93,8 % |
| Clés sur quatre | 0,0234 | 94,1 % |
| Requêtes, clés et valeurs sur quatre | 0,0258 | 93,9 % |
| Clés sur quatre, le reste sur six | 0,0281 | 93,4 % |
| Toutes sur cinq | 0,0291 | 92,9 % |
| Requêtes, clés, valeurs et sorties sur quatre | 0,0421 | 91,8 % |
| Toutes sur quatre | 0,0510 | 90,6 % |

Trois jeux de réponses ont passé l'examen des 60 textes : les six bits, d'abord simulés en BF16 (regret de 0,00794, écart de 0,0001 [−0,0014 ; 0,0016]) puis avec ces produits, et la variante sur quatre bits ci-dessous.

## Alternatives écartées

- **Quatre bits pour les requêtes, les clés et les valeurs** : environ 13,1 ms par jeton sans drafter, un peu mieux que six bits partout, mais un regret de 0,00967 et un écart de 0,0018 [−0,0009 ; 0,0050] avec Strata : hors de la marge.
- **Allumer le réglage par défaut** : la marge n'est tenue que de justesse, et deux textes longs n'y gagnent rien.
- **Une transformée de Hadamard avant l'arrondi**, comme le font les noyaux du tronc de Strata : elle étale les grands poids, mais transforme chaque entrée. À essayer si quatre bits doivent être repris.

## Conséquences

- Deux shaders de plus, `matvec_int6.comp` et `coopmat_int6.comp`.
- Sans matrices coopératives `int8`, un prompt se lit par produits de quelques jetons : plus lentement qu'avec un octet, qui a ses tuiles.
- Une seule carte a été mesurée.
