# 0143. Attendre moins dans l'attention et le routeur

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #408 ; prolonge les ADR [0115](0115-partager-dans-un-groupe-ce-qui-n-est-pas-une-somme.md) et [0121](0121-charger-une-fois-par-tete-ce-que-ses-valeurs-partagent.md)

## Contexte

L'attention creuse prenait 1,23 ms par passe, que la passe lise un, deux ou trois jetons : la carte y attend plus qu'elle ne calcule. Le routeur, exécuté 28 fois, prenait 0,5 ms. Ensemble, avec le brouillon, c'était environ un dixième de la génération.

## Décision

Quatre shaders changent la façon de lire, jamais l'ordre d'une somme :

- **`sparse_attend`** : une invocation calcule les produits d'une position pour quatre têtes, et non plus pour les seize l'une après l'autre. Les poids et ce qui décrit chaque position sont lus par quatre mots dans la mémoire partagée. Les valeurs décodées sont toutes lues avant les additions.
- **`route`** : un candidat (score, logit, numéro) se lit d'un coup, et les huit à comparer sont lus avant la première comparaison. Le meilleur d'une invocation est gardé dans des variables : lire un tableau de registres à un indice propre à chaque invocation est lent. Les places des experts sont cherchées une fois tous les choix faits.
- **`fp8_rows`** : les valeurs sont lues par seize.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, sur une machine occupée par ailleurs. Une étape seule, aux tailles de Mistral 5 Nano (`LOCALMIND_TEST_TIMING=1`), avec la même empreinte des bits avant et après :

| Étape | Avant (µs) | Après |
|---|---:|---:|
| `sparseAttend`, 1 024 positions choisies | 107 | 48 à 62 |
| `sparseAttend`, 2 048 positions | 212 | 110 à 174 |
| `route` | 21 | 10 |
| `fp8Rows`, 4 096 blocs de 128 | 69 | 22 à 24 |

Mistral 5 Nano, moteurs de copie (ADR 0134), tronc entier sur la carte (`--whole-trunk on`), 300 jetons, les deux versions en alternance :

| Prompt | Génération avant (jetons/s) | Après | Lecture avant | Après |
|---|---:|---:|---:|---:|
| Prose | 74,5 ; 70,2 | 78,6 ; 76,8 | 1 050 ; 1 046 | 1 067 ; 1 061 |
| Code | 76,0 ; 77,9 | 80,3 ; 83,4 | 1 025 ; 1 031 | 1 031 ; 1 063 |

Les réponses sont les mêmes. Aucune autre carte n'a été essayée.

## Alternatives écartées

- **Deux valeurs par invocation** dans la moyenne de l'attention : 5 à 10 µs de moins, pour deux fois plus de lectures. Un prompt, qui remplit déjà la carte, pourrait y perdre.
- **Décoder les valeurs par le calcul** plutôt que par la table : plus lent, 53 µs contre 39 pour ce passage.
- **Lire par seize dans `indexer_scores`** : aucun gain.

## Conséquences

- Ces formes ne dépendent d'aucun réglage : elles font le même travail avec moins d'attentes. Rien n'est donc choisi selon la carte.
- La mémoire partagée reste sous les 16 Kio que tout appareil Vulkan offre.
