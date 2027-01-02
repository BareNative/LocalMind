# 0207. Lire d'avance sur le disque les experts probables du bloc suivant d'un prompt

- **Statut** : proposée
- **Date** : 2027-01-02
- **Tickets et PR liés** : #174, #403 ; suit l'[ADR 0205](0205-faire-passer-les-experts-d-un-prompt-par-un-tampon.md), prolonge l'[ADR 0125](0125-copier-d-avance-les-experts-probables-du-bloc-suivant.md)

## Contexte

Quand la mémoire ne tient pas tous les experts, le disque fait l'essentiel de la lecture d'un prompt. Sur une machine de 16 Go, un prompt
de 486 jetons demande 10 000 experts différents et en lit 6 700 sur le disque, soit 22,6 Go.

Ces lectures ne commençaient qu'une fois les experts d'un bloc choisis par son routeur. Pendant que la carte calculait l'attention et le
routeur du bloc suivant, le disque attendait : environ 5 s sur 23.

L'ADR 0125 copie déjà d'avance vers la carte les experts probables du bloc suivant, mais seulement ceux que la mémoire vive tient déjà.

## Décision

- **Dès que les lectures d'un bloc sont toutes demandées, celles des experts les plus probables du bloc suivant le sont aussi**, pour un
  prompt lu par groupes. Les plus probables sont ceux que le profil d'usage et la conversation placent en tête, parmi les absents.
- **Elles passent après celles qu'un routeur a demandées.** Une supposition juste rejoint la file normale dès que le routeur la confirme.
- **Leur nombre suit leur justesse.** Il part d'un huitième des jetons du morceau, entre 4 et 64, double quand trois suppositions sur
  quatre sont justes, jusqu'à 128, et diminue de moitié quand moins d'une sur deux l'est, jusqu'à 4.
- **L'arène garde de la place pour les autres** : un huitième au plus leur est donné, et rien quand le bloc en cours en tient plus des trois quarts.
  Une demande qui ne trouve plus de place parce que des lectures abandonnées finissent encore attend leur fin, au lieu d'échouer.
- **`--no-prefetch` rend l'ancienne voie.** C'est le réglage qui commandait déjà le départ anticipé des experts d'un bloc ; la recherche automatique l'essaie.
- Un enregistrement des routes, ou des choix imposés, n'en contient aucune : ils décrivent ce que le prompt demande.

## Mesures

GeForce RTX 4060 Ti 16 Go par CUDA, Core i7-8700, 16 Go de RAM, SSD NVMe PCIe 3.0, Windows 11, Mistral 5 Nano, réglages par défaut, 16
jetons à température 0 sauf mention contraire, en partie en alternance :

| Lecture du prompt (s) | Sans | Avec |
|---|---:|---:|
| 486 jetons | 21,4 | 18,9 ; 19,0 |
| 486 jetons, puis 96 écrits, version finale | 22,2 ; 22,9 | 19,9 ; 21,2 |
| 486 jetons, version qui partait toujours de 32 | 22,1 ; 22,2 | 19,4 ; 19,4 |
| 34 jetons | 5,9 ; 5,9 | 5,3 ; 6,4 |

Sur le long prompt, environ 3 200 experts sur les 6 700 lus le sont d'avance à bon escient. Dans un essai préalable qui en demandait un
nombre fixe, 96 à 97 % des suppositions étaient justes. Sur le court, l'écart est dans la dispersion.

La génération qui suit ne ralentit pas : 6,5 et 7,1 jetons/s avec, 6,2 et 6,5 sans.

**Justesse** : rien ne change dans ce qui est calculé pour le prompt. L'arène finit avec d'autres experts, ce qui peut changer ceux que le
cache de la carte admet ensuite, et donc les derniers bits de la génération. Sur le petit modèle des tests, les scores restent à 10⁻³ près.

## Alternatives écartées

- **Un nombre fixe** : 32, 64 ou 128 se valent sur le long prompt, mais un court demande peu d'experts par bloc et se trompe plus souvent.
- **Changer le nombre de lectures simultanées** : 3, 4 et 16 n'ont pas donné mieux que 8.

## Conséquences

- Une supposition fausse coûte une lecture, environ 2,5 ms ici, et une place de l'arène.
- Seuls des experts absents des deux mémoires sont lus d'avance : là où elles les tiennent tous, cela n'arrive que tant qu'elles se remplissent.
- Le disque reste le frein : pendant un prompt, il donne 1,2 Go/s, contre 1,6 dans un essai isolé de lectures de la même taille.
- Une seule machine a été mesurée.
