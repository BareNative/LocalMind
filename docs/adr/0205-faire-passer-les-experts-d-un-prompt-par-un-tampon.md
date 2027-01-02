# 0205. Calculer sur la carte les experts d'un prompt, même quand l'arène n'est pas lue par elle

- **Statut** : proposée
- **Date** : 2027-01-02
- **Tickets et PR liés** : #403, #409, #174 ; étend à CUDA l'[ADR 0105](0105-calculer-les-experts-de-l-hote-par-groupes-sur-hip.md), applique l'[ADR 0170](0170-choisir-chaque-optimisation-selon-le-materiel.md)

## Contexte

Lire un prompt par groupes demande chaque expert une fois pour tous les jetons qui l'ont choisi. Jusqu'ici, il fallait pour cela une arène donnée par le pilote, que la carte lit par son lien ; et le même choix (`missingExperts`) décidait de qui calcule les experts absents pendant la génération.

Sur une machine de 16 Go sous Windows, les deux besoins s'opposent :

- **La mémoire que la carte peut lire est comptée.** Windows en partage la moitié, et LocalMind en laisse 4 Gio aux autres programmes : il reste environ 3,4 Gio pour une arène de 5 Gio. Le pilote ne la donne donc pas, et le prompt est lu par morceaux de 32 jetons, chacun redemandant ses experts au disque.
- **Une arène plus petite, lue par la carte, ralentit la génération.** Avec 3 Gio, le prompt est lu en 26 à 27 s au lieu de 61 à 70, mais la génération tombe à 3,9–4,1 jetons/s, contre 4,9–5,0 par le processeur avec la même arène et 6,0 avec 5 Gio. Il manque des experts aux deux mémoires : le programme d'un jeton s'arrête pour le disque de toute façon.

## Décision

- **CUDA reçoit les noyaux de groupes de HIP** (`hip/grouped.hip`, compilé pour les deux).
- **Quand l'arène n'est pas au pilote, les experts d'un prompt passent par un tampon** de 64 blocs au plus (160 Mio pour Mistral 5 Nano), que le pilote donne. Ils sont lus du disque dans l'arène, copiés dans le tampon par les fils du processeur, et calculés là par la carte. Un programme est terminé avant que ses blocs ne resservent.
- **Le tampon est pris sur la part de l'arène**, sans rien demander de plus à la machine. Il est ouvert avant elle, et seuls les blocs gardés sont décomptés. Sa marge de mémoire se lit à ce moment-là : l'arène peut être paginée, pas lui.
- **Quand le pilote ne peut pas donner toute l'arène demandée, elle reste dans la mémoire du processus**, au lieu d'être réduite ; le processeur calcule alors les experts absents pendant la génération. Quand il le peut, rien ne change : la mesure du chargement choisit entre le lien et le processeur, même si l'arène est incomplète.
- **Une mesure décide du tampon** : il n'est gardé que si la carte calcule deux experts par le lien plus vite que le processeur. `--missing-experts processor` rend l'ancienne voie.
- **Après le chargement de la carte, les pages des fichiers de poids sont rendues à Windows**, qui les compte comme prises tant qu'elles sont dans l'espace de travail du processus : 0,84 Go disponible avant, environ 10 après.

## Mesures

GeForce RTX 4060 Ti 16 Go, Core i7-8700, 16 Go de RAM, Windows 11, pilote 617.42, Mistral 5 Nano, tronc sur six bits, réglages par défaut, 64 jetons à température 0. Cinq courses avant, trois après, en partie en alternance ; médiane, puis plus petite et plus grande valeur :

| Prompt de 486 jetons | Avant | Après |
|---|---:|---:|
| Lecture du prompt (s) | 47,3 [42,9 ; 50,7] | **21,6** [21,5 ; 22,1] |
| Génération (jetons/s) | 7,10 [6,81 ; 7,51] | 6,68 [6,57 ; 6,99] |
| Lectures du disque par jeton, prompt compris | 27,9 à 31,5 | 15,0 à 16,1 |
| Emplacements de l'arène | 2 040 à 2 405 | 1 912 à 2 336 |

La génération suit la taille de l'arène, qui dépend de la mémoire libre au chargement : la course à 6,99 jetons/s est celle des 2 336 emplacements. Une perte de quelques pour cent n'est pas exclue.

Avec un prompt de 34 jetons, une course de chaque, sur une version antérieure : lecture en 5,8 et 5,6 s, génération à 7,8 et 7,2 jetons/s. Une seule course ne dit pas si cet écart est réel ; la carte y a 3 046 emplacements d'experts au lieu de 3 133, la différence allant à la mémoire de travail des groupes.

Une première version laissait au processeur la génération dès que le cache et l'arène ne tenaient pas tous les experts. Sur une Radeon AI PRO R9700 avec Vulkan, `--expert-ram 16`, prompts de 2 077 jetons (prose ; code), 128 jetons écrits :

| | Premier texte (s) | Génération (jetons/s) |
|---|---:|---:|
| Arène au pilote, `auto` (deux courses) | 1,66 ; 1,73–1,74 | 58,8–59,7 ; 63,0–65,0 |
| Cette première version (deux courses) | 3,47–3,54 ; 3,66–3,68 | 36,3–37,9 ; 36,8–37,0 |
| Sans tampon, `processor` (une course) | 12,35 ; 13,09 | 38,5 ; 38,7 |
| Version retenue, `auto` (une course) | 1,68 ; 1,72 | 59,8 ; 65,3 |

Le tampon vaut donc bien mieux que le processeur pour un prompt, mais une arène que la carte lit en entier vaut mieux que lui.

**Justesse** : aucune mesure sur les textes de référence. Les réponses changent, parce que d'autres experts sont calculés par la carte plutôt que par le processeur, dont les derniers bits diffèrent. Sur le petit modèle des tests, les scores après un prompt sont ceux d'une arène lue par la carte à 10⁻³ près, quels que soient les morceaux et la taille du tampon.

## Alternatives écartées

- **Une arène plus petite lue par la carte pour tout** : la génération y perd un tiers (ci-dessus).
- **Laisser moins de 4 Gio aux autres programmes** : la mémoire partagée par Windows est commune à tous. Une arène ainsi agrandie, mais encore incomplète, donnait 25,4 s de lecture et 5,9 jetons/s (une course).
- **Faire entrer les experts dans le cache couche par couche pendant le prompt** : 32 par couche n'ont rien apporté à la génération (3,98 jetons/s contre 4,05) et ont coûté 4 s de lecture.

## Conséquences

- Le disque prend encore l'essentiel de la lecture du prompt : environ 22 s sur toute la course, prompt et génération compris.
- Chaque expert d'un prompt est copié une fois de plus en mémoire vive.
- Le tampon sert aussi avec Vulkan, où il passe les mêmes tests ; sa vitesse n'y a pas été mesurée. Direct3D 12 et Metal n'ont pas les noyaux de groupes.
- Sur la machine mesurée ici, demander une arène assez petite pour que le pilote la donne (3 Gio) fait choisir le lien, plus lent en génération que le processeur : la mesure du chargement ne voit pas les arrêts pour le disque. `--missing-experts processor` l'évite, mais rend aussi l'ancienne lecture du prompt.
- Le tampon de la version retenue n'a été chronométré que sur la RTX 4060 Ti ; sur la R9700, le pilote donne l'arène et il ne sert pas.
- Quand le processeur calcule les experts absents, les réponses à température 0 peuvent varier d'une course à l'autre : c'était déjà le cas avant cette décision (R9700, `--missing-experts processor`).
