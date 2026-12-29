# 0141. De grandes réserves d'experts

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #408, #493 ; complète les ADR [0100](0100-prendre-l-arene-des-experts-dans-la-memoire-du-pilote.md) et [0117](0117-garder-les-entrees-des-experts-pour-plusieurs-lignes.md)

## Contexte

Les experts, ceux de la carte et ceux de l'hôte, sont rangés dans des réserves de 1 Gio au plus. Un shader ne lit qu'une réserve à la fois. À chaque couche et pour chaque jeton, le programme lance donc deux calculs par réserve, même quand elle ne contient aucun des dix experts choisis : le processeur ne sait pas d'avance lesquels le seront. Avec 70 réserves, cela fait 140 lancements par couche, presque tous vides.

## Décision

- **Une réserve est aussi grande que le pilote le permet**, entre 1 et 4 Gio : la plus petite des deux limites `maxMemoryAllocationSize` et `maxStorageBufferRange`. Un appareil Vulkan 1.0, qui ne dit pas la première, garde 1 Gio.
- **Quand la carte n'a plus autant de place d'un seul tenant, la dernière réserve est plus petite**, par pas de 1 Gio. La mémoire de l'hôte est redemandée par morceaux de 1 Gio si les grands sont refusés.
- `LOCALMIND_EXPERT_ARENA_MIB=<Mio>` impose une taille plus petite, pour comparer. La description du moteur donne le nombre de morceaux (`expertPieces`).

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, moteurs de copie (ADR 0134), 300 jetons, sur une machine occupée par ailleurs.

Même exécutable, prose, tronc entier sur la carte (`--whole-trunk on`), une course par taille :

| Taille au plus | Morceaux | Génération (jetons/s) |
|---|---:|---:|
| 1 Gio | 70 | 69,4 |
| 2 Gio | 36 | 70,9 |
| 4 Gio | 19 | 73,2 |

Réglages par défaut, avant et après en alternance :

| Prompt | Avant (jetons/s) | Après |
|---|---:|---:|
| Français | 53,6 ; 56,2 | 57,1 ; 55,9 |
| Prose | 53,3 ; 52,1 | 54,9 ; 54,1 |
| Code | 57,5 ; 58,1 | 58,1 ; 59,5 |

Les réponses sont les mêmes. La lecture des prompts ne change pas de façon mesurable. Aucune autre carte n'a été essayée.

## Alternatives écartées

- **Une seule réserve adressée par pointeurs** (`bufferDeviceAddress`) : un seul lancement par couche, mais tous les shaders d'experts sont à réécrire, et l'extension manque à certains appareils. À reprendre si les lancements vides pèsent encore.
- **Mesurer la meilleure taille au chargement** : il faudrait allouer deux fois des dizaines de gigaoctets. Moins de lancements ne peut guère coûter plus, et la variable permet de le vérifier ailleurs.

## Conséquences

- Les tests d'un appareil aux petites liaisons (`bindingRange`) couvrent toujours le cas de nombreuses réserves. Les décalages au-delà de 1 Gio ne sont vérifiés qu'avec le vrai modèle, par l'identité des réponses.
- Les backends HIP et CUDA ne changent pas : ils adressent leurs réserves par pointeurs.
