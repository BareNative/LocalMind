# 0118. Enregistrer d'avance les passes qui peuvent suivre celle du drafter

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #408 ; prolonge les ADR 0093, 0110 et 0112

## Contexte

L'ADR 0112 enregistre le programme du jeton suivant pendant que la carte calcule le courant, mais seulement sans drafter. Avec lui, le programme d'une passe était enregistré à l'envoi, et la carte
attendait : 1,7 ms pour un jeton, 3,2 pour deux, 4,9 pour trois, 6,3 pour quatre, sur des itérations d'environ 37 ms. On ne sait pas d'avance combien de jetons la passe suivante jugera, ni combien
de ceux de la passe en cours seront gardés.

## Décision

- **Le périphérique garde cinq programmes préparés au lieu d'un**, chacun dans une place à lui, avec ses commandes et ses tampons de transfert : `prepare(programme, place)` et
  `submitPrepared(place)`.
- **Pendant une passe, le moteur enregistre celles d'un, deux, trois et quatre jetons qui peuvent la suivre**, les plus courtes d'abord, en supposant que tous les jetons de la passe seront gardés.
  C'est le cas le plus fréquent, puisque le drafter ne propose que ce qui sera sans doute accepté (ADR 0111).
- **Une passe préparée ne sert que si les caches ont les lignes prévues.** Quand un jeton est refusé, la passe suivante enregistre la sienne à l'envoi, comme avant.
- **Le moteur s'arrête d'enregistrer quand la passe en cours est finie, ou va l'être** d'après les derniers temps mesurés : un enregistrement qui déborde retarderait la passe suivante.
- **Un jeton sans proposition passe par une passe d'un jeton**, quand les autres vont par programme, pour profiter de la même avance.

## Mesures

Mistral 5 Nano, Radeon AI PRO R9700, Vulkan, réglages par défaut, prompts de 2 077 jetons, 256 jetons à température 0, en jetons/s. « Avant » est la mesure de la PR de l'ADR 0116, « Après » comprend aussi
l'ADR 0117 ; deux courses de chaque, prises à des moments différents. Les textes sont les mêmes.

| Texte | Sans drafter, avant | Sans drafter, après | Avec drafter, avant | Avec drafter, après |
|---|---:|---:|---:|---:|
| Français | 43,5 ; 43,6 | 44,1 ; 44,1 | 44,6 ; 44,7 | 49,3 ; 48,9 |
| Prose | 43,6 ; 43,6 | 44,5 ; 44,4 | 47,7 ; 48,1 | 53,5 ; 52,5 |
| Code | 43,1 ; 43,2 | 44,0 ; 44,3 | 46,5 ; 46,8 | 50,7 ; 50,4 |

L'ADR 0117 seule avait porté la prose à 49,0 avec le drafter (une course) : le reste vient de cette décision. Sur une course par texte, 112 à 132 programmes sur 146 à 168 étaient enregistrés d'avance.

## Alternatives écartées

- **Préparer aussi les passes qui suivent un refus** : il faudrait une variante de plus par nombre de jetons gardés, et le temps d'une passe ne suffit pas à les enregistrer toutes.

## Conséquences

- Les programmes préparés qui ne servent pas sont perdus : du temps de processeur, pendant que l'hôte attendait la carte.
- Chaque place garde ses tampons de transfert, qui grandissent avec son plus gros programme.
- Combien de passes sont préparées dépend des temps mesurés, donc de la machine ; les jetons n'en dépendent pas.
- HIP, CUDA, Metal et Direct3D 12 gardent le programme et l'enregistrent à l'envoi : ils n'y gagnent que sa composition.
