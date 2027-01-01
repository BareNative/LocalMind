# 0190. En mémoire unifiée, compter le tronc à sa taille arrondie et lui donner la place

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #579, #493 ; complète l'[ADR 0027](0027-arene-des-experts-en-memoire-unifiee.md)

## Contexte

Le GPU arrondit les matrices BF16 du tronc et de la tête sur huit ou six bits (ADR 0152, 0175). Pour Mistral 5 Nano elles passent de
5,5 Gio à 2,9 ou 2,2. Le plan les comptait encore à leur taille d'origine. Il retranchait aussi du budget du GPU la table
d'embeddings (1,5 Gio), dont un jeton ne lit qu'une ligne.

Sur un MacBook Air M2 de 16 Go où d'autres programmes travaillent, 4 à 5 Gio sont disponibles. Le plan y mettait 0,1 Gio du tronc sur
le GPU. Le processeur lisait le reste à chaque jeton, en BF16, dans des fichiers projetés que le système relisait du disque.

Secondes par jeton, Vulkan, température 0, 24 jetons, un essai par ligne (un job de CI occupait aussi la machine pour les quatre dernières) :

| Placement | Arène | Secondes par jeton |
|---|---:|---:|
| Plan d'avant | 1 Gio | 7,7 |
| Tronc arrondi compté sur huit bits, 1,2 Gio sur le GPU | 1 Gio | 1,1 à 1,7 |
| Tout le tronc sur le GPU, huit bits | 0,25 Gio | 1,4 |
| Tout le tronc sur le GPU, six bits | 1 Gio | 0,6 à 0,9 |
| Tout le tronc sur le GPU, six bits | 0,25 Gio | 0,6 à 0,7 |

## Décision

En mémoire unifiée seulement :

- **Le plan compte les matrices comme le GPU les garde**, aux conditions de `NemoChonk::upload()` : BF16 sans échelles du modèle, largeur
  multiple de 32, réglage en service, Vulkan. Le choix laissé à la carte est compté sur huit bits, la plus grande des deux tailles.
- **Quand le tronc manque de place**, la réserve du système descend de 2 Gio jusqu'à 512 Mio et l'arène des experts de 1 Gio à 256 Mio,
  d'autant qu'il faut et pas plus. Une note du plan le dit.
- **La table d'embeddings reste alors dans son fichier.** L'application ne la retranche plus que si le plan l'a comptée en mémoire.

## Alternatives écartées

- **Garder 2 Gio au système dans tous les cas** : ce que le GPU ne prend pas, le processeur le lit en deux fois plus d'octets.
- **Arrondir aussi les matrices que le processeur calcule** : il lui faudrait ses propres produits, et elles quitteraient les fichiers
  projetés pour une mémoire que le système ne peut pas reprendre.
- **Faire de même pour les cartes dédiées** : la place gagnée irait aux experts et changerait leur nombre. À mesurer à part.

## Conséquences

- Une machine juste en mémoire laisse moins aux autres programmes : le système compresse ou écrit davantage leurs pages.
- Un modèle dont les valeurs refusent l'arrondi n'a pas la place que le plan annonce ; les dernières matrices restent alors au processeur.
- Par Metal rien ne change encore : il n'a pas ces produits.
- Avant le téléchargement d'un modèle, ses matrices ne sont pas connues et le plan reste celui d'avant.
