# 0194. Lire huit lignes côte à côte dans les produits Metal

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #591 ; complète l'[ADR 0073](0073-prompts-metal-par-tuiles.md) et l'[ADR 0191](0191-calculer-les-matrices-arrondies-par-metal.md)

## Contexte

L'ADR 0073 relevait que MLX fait les mêmes produits FP8 jusqu'à trois fois plus vite que nous. Un banc isolé en montre trois causes :

- le noyau d'un seul vecteur lisait les lignes d'un groupe l'une après l'autre : il prenait deux fois le temps de la tuile, qui calcule
  pourtant quatre vecteurs ;
- le décodage E4M3 passait par un branchement, et ne servait qu'à quatre vecteurs ;
- les tuiles refusaient un écart entre deux jetons : les projections des mixeurs se faisaient un jeton à la fois.

## Décision

- **Un seul gabarit, `tile()`**, pour tous les formats et tous les nombres de vecteurs. Il garde l'ordre des sommes d'avant : les réponses ne
  changent pas.
- Un vecteur seul passe par des groupes de **8 lignes lues côte à côte**.
- Plusieurs vecteurs : 8 lignes × 4 vecteurs ; au-delà de quatre, **4 lignes × 8 vecteurs** pour les formats qu'il faut décoder. BF16 garde
  8 × 4.
- Un code E4M3 devient un flottant par les bits d'un `half`, sans branchement.
- Ces noyaux prennent les écarts entre jetons, l'arrêt d'un programme et l'arrondi du résultat.
- Le six bits prend l'ordre des autres formats : il donne maintenant aussi les bits des mêmes nombres en BF16.

## Mesures

Apple M2. Noyaux isolés, matrice de 8192 × 3072, temps du GPU à fréquence établie (lots de 40 vecteurs ou de quatre produits) :

| Format | 1 vecteur, avant | après | 32 vecteurs, avant | après |
|---|---:|---:|---:|---:|
| BF16 | 1,11 ms | 0,53 ms | 2,07 ms | 2,08 ms |
| FP8 | 1,18 ms | 0,29 ms | 4,60 ms | 2,67 ms |
| Huit bits | 1,03 ms | 0,29 ms | 3,13 ms | 2,32 ms |
| Six bits | 0,40 ms | 0,46 ms | 8,62 ms | 3,11 ms |

Mistral 5 Nano, réglages par défaut, température 0, les deux versions en alternance, médianes ; les textes sont identiques :

| | Avant | Après |
|---|---:|---:|
| Prompt de 36 jetons (trois courses) | 9,6 s | 6,3 s |
| Prompt de 675 jetons (deux courses) | 139,7 s | 94,6 s |
| Un jeton de réponse (trois courses) | 0,44 s | 0,40 s |

Une course d'avant, deux fois plus lente que les autres, compte dans la première ligne et la dernière.

## Alternatives écartées

- **Une ligne par invocation, sommée dans quatre voies** : aussi rapide pour un vecteur dans une première mesure, mais pas à fréquence établie,
  et 1,8 fois plus lent que les tuiles pour 32 vecteurs en BF16.
- **Décoder les poids d'un bloc une fois pour 32 vecteurs, en mémoire de groupe** : 3,6 ms en FP8 et 4,2 en BF16. Les barrières coûtent plus
  que le décodage.
- **Tuiles de 2 × 16** : 3,2 ms sur huit bits.

## Conséquences

- Un vecteur seul lit ses poids à environ 90 Go/s, proche de la mémoire de la puce : il reste peu à gagner de ce côté.
- Sur un Mac de 16 Go, le reste du temps va surtout à la lecture des experts sur le SSD.
- Sur six bits, les réponses changent dans leurs derniers bits, et un vecteur seul y perd un peu. Ce n'est pas le réglage par défaut.
- Une seule puce a été mesurée.
