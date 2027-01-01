# 0187. Ne lire que les scores des jetons possibles

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #403, #505 ; prolonge l'ADR [0160](0160-calculer-les-scores-dans-le-programme-de-la-passe.md)

## Contexte

Après chaque passe, l'hôte recopiait les scores de tout le vocabulaire : 262 144 par jeton, soit 1 Mio, et 2 à 3 Mio par passe. La copie prenait environ 0,33 ms et la recherche du meilleur 0,1 ms, pendant que la carte attendait. Plusieurs fils s'y mettaient déjà : c'est la mémoire vive qui limite.

Or presque tous ces scores sont inutiles. Un jeton n'est tiré que si sa probabilité atteint `min_p` fois celle du meilleur. Avec les réglages par défaut (`min_p` 0,005, température 1), son score est au plus 5,3 sous le premier. À température 0, seul le premier compte.

## Décision

- **La carte dresse la liste des scores assez proches du meilleur** : une étape de programme, `shortlist`, cherche le plus grand puis range les indices et les valeurs qui le suivent de près, 1 024 au plus.
- **L'hôte décide** : la liste prend une petite marge, l'hôte la trie par numéro de jeton et applique la règle exacte. Le jeton tiré est celui que donnaient tous les scores, graine comprise.
- **Si la liste déborde, ou si un score n'est pas un nombre fini, l'hôte lit tous les scores**, comme avant. Il le fait aussi sans `min_p`, et sur un périphérique qui n'a pas cette étape (`shortlists()`).
- **Le brouillon garde tous ses scores** : il en a quatre fois moins, et la confiance qu'on lui accorde se calcule sur leur ensemble.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, réglages par défaut du moteur, température 0, 256 jetons, trois courses de chaque version en alternance, mêmes réponses. La version « avant » a déjà l'ADR 0186 :

| Prompt | Avant (jetons/s) | Après | Écart des moyennes |
|---|---:|---:|---:|
| `prose-short` | 89,4 ; 87,1 ; 88,9 | 91,4 ; 93,1 ; 93,0 | +4,6 % |
| `code-short` | 97,6 ; 97,6 ; 94,6 | 101,1 ; 101,3 ; 100,1 | +4,4 % |
| `french-short` | 103,4 ; 101,4 ; 99,6 | 105,4 ; 104,2 ; 103,8 | +3,0 % |

À température 1 avec une graine fixe, 300 jetons, une course : 83,3 puis 86,6 jetons/s, le même texte, et aucun débordement de la liste. Aucune autre carte n'a été essayée.

## Alternatives écartées

- **Copier les scores par plus de fils** : aucun gain.
- **Ne chercher que le meilleur sur la carte** : plus simple, mais ne sert qu'à température 0.
- **Préparer d'avance le programme du brouillon**, l'autre attente de l'hôte entre deux passes : 0,6 % de gain pour une centaine de lignes.

## Conséquences

- Qui veut tous les scores après une passe ne les obtient plus pendant une génération : `forwardMany()` les donne toujours.
- `listedScores` compte, dans les statistiques, les jetons tirés d'une liste. `wholeScores` rétablit la lecture complète, pour les tests.
- HIP, CUDA et Metal lisent encore tout : l'étape reste à y écrire.
