# 0142. Garder les commandes d'une passe à l'autre

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #408, #493 ; revient en partie sur l'ADR [0093](0093-mesurer-le-rejeu-et-la-preparation-des-programmes-vulkan.md)

## Contexte

Écrire les commandes d'une passe prend environ 1,8 ms de processeur pour un jeton et 6,9 ms pour quatre. Le moteur le fait d'avance, pendant que la carte calcule la passe précédente. Mais il prépare une passe de chaque longueur, et celles de trois ou quatre jetons n'étaient pas toujours prêtes, ni celles qui suivent un brouillon refusé.

L'ADR 0093 avait écarté le rejeu : les programmes dépendaient de la position, et deux se ressemblaient rarement. Un jeton entier tient maintenant dans un seul programme. Seuls ses 8 blocs à attention, sur 72, dépendent de la position.

## Décision

- **Un programme qui s'arrête à son drapeau est découpé en sections**, une par couche d'experts. Quand une section revient avec les mêmes étapes, ses commandes sont écrites dans un tampon secondaire, puis rejouées les fois suivantes.
- **Une section n'est rejouée que si rien de ce qu'elle nomme n'a changé** : ses étapes, ce qui la précède dans le programme, et un compteur qui avance à chaque tampon créé ou détruit. Les travaux groupés d'un prompt ne sont jamais rejoués : ils dépendent de la mémoire de l'hôte.
- **Huit passes sont préparées d'avance** au lieu de six : quatre longueurs, après un brouillon accepté ou refusé.
- **Six jeux de commandes au repos** gardent les programmes de formes différentes. Un programme reprend celui de sa forme, sinon le plus ancien.
- `LOCALMIND_RECORD_ANEW=1` écrit tout à chaque fois, comme avant, pour comparer. L'activité du périphérique compte les étapes rejouées (`reused`).

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, moteurs de copie (ADR 0134), 300 jetons, sur une machine occupée par ailleurs.

Écrire d'avance une passe de 1, 2, 3 et 4 jetons prend en moyenne 0,9, 1,6, 2,3 et 2,9 ms, contre 1,8, 3,5, 5,2 et 6,9 ms avant.

Même exécutable, tronc entier sur la carte (`--whole-trunk on`), une course chacune :

| Prompt | Tout écrire (jetons/s) | Garder | Passes prêtes d'avance |
|---|---:|---:|---|
| Prose | 72,8 | 74,5 | 158 puis 173 sur 187 |
| Code | 76,3 | 79,6 | 163 puis 168 sur 176 |

Avec les réglages par défaut, aucun gain mesurable : 57,7 et 58,6 jetons/s avant, 58,1 et 57,9 après, sur le prompt français. Presque toutes les passes y étaient déjà prêtes à temps.

Les réponses sont les mêmes.

## Alternatives écartées

- **Rejouer un programme entier** : les blocs à attention changent à chaque jeton.
- **Donner la position dans un tampon** pour rendre toutes les sections identiques : il faudrait réécrire les shaders d'attention, dont le nombre de lancements dépend aussi de la position.
- **Accélérer la recherche des dépendances**, environ un tiers du temps d'écriture : utile encore pour les sections non rejouées, à faire à part.

## Conséquences

- Une étape nouvelle qui lit la mémoire de l'hôte pendant l'écriture des commandes doit être exclue du rejeu (`alike`), et tout nouvel objet nommé par les commandes doit faire avancer le compteur.
- Un test répète des programmes en changeant leurs valeurs, leurs adresses et la taille des tampons. Il échoue si le compteur n'avance pas.
