# 0220. Partager les copies d'experts d'un prompt avec le processeur

- **Statut** : proposée
- **Date** : 2027-01-02
- **Tickets et PR liés** : #493 ; complète les ADR [0125](0125-copier-d-avance-les-experts-probables-du-bloc-suivant.md), [0134](0134-copier-les-experts-par-les-moteurs-de-copie.md) et [0174](0174-copier-les-experts-absents-pendant-que-la-carte-calcule.md)

## Contexte

Pendant la lecture d'un prompt, deux files de calcul copient d'avance les experts du bloc suivant (ADR 0125). Elles donnent environ 13 Go/s pendant que la carte calcule, la moitié de ce que le bus permet. Les experts qui n'ont pas pu être copiés le sont ensuite par des noyaux, et la carte ne fait alors rien d'autre : sur la Radeon AI PRO R9700, environ 0,3 s d'un prompt de 2 077 jetons lu en 1,37 s.

Les moteurs de copie évitent cela, mais Mesa les cache derrière une option expérimentale (ADR 0134). Pendant une réponse, des fils du processeur écrivent déjà eux-mêmes dans la mémoire de la carte (ADR 0174).

## Décision

- **Deux fils du processeur écrivent la moitié des experts copiés d'avance, les deux files copient l'autre moitié.** L'hôte attend les deux avant d'envoyer le programme qui lit ces places ; cet envoi rend visible à la carte ce que les fils ont écrit.
- **Chaque morceau est relu** d'un octet après son écriture, comme dans l'ADR 0174, pour ne pas partir avant que le bus l'ait porté.
- **Le choix se fait au chargement** (`lm.trials`) : seize experts sont copiés par les files seules puis avec les fils, pendant que la carte déplace sa propre mémoire. Au repos, les files remplissent le bus à elles seules et la mesure ne dirait rien. Les fils servent s'ils font gagner au moins un dixième.
- **Avec eux, 13/16 des experts d'un bloc ont leur place**, comme avec les moteurs de copie. Sans eux, la part reste 7/16, et ce qui dépasse retourne au cache.
- L'essai n'a lieu que sur une carte dédiée qui montre toute sa mémoire au processeur, sans moteurs de copie visibles, avec au moins huit fils matériels.
- `LOCALMIND_SHARE_COPIES=0` ou `1` impose le choix. La description du moteur le donne (`sharesCopies`).

Seul change l'endroit d'où vient la copie, jamais ce qui est calculé.

## Mesures

Radeon AI PRO R9700 (RADV, Mesa 26.2.4), Ryzen 9 3900X, Mistral 5 Nano, sans moteurs de copie. Secondes jusqu'au premier jeton, deux courses alternées, chaque fois après un chargement :

| Prompt | Files seules | Avec les fils |
|---|---:|---:|
| Français, 2 077 jetons | 1,42 et 1,42 | 1,20 et 1,23 |
| Prose, 2 077 jetons | 1,32 et 1,34 | 1,12 et 1,14 |
| Code, 2 077 jetons | 1,34 et 1,36 | 1,17 et 1,21 |
| Prose, 11 439 jetons | 5,84 et 5,72 | 5,40 et 5,31 |

Une demande de 2 086 jetons et sa réponse de 200 jetons prennent 3,10 à 3,19 s au lieu de 3,29 et 3,30 s. À 256 jetons, les réponses de trois prompts sont celles d'avant.

Au chargement, seize experts prennent 4,1 et 4,2 ms avec les fils, 7,9 et 8,0 ms sans eux. Le chargement dure environ 0,5 s de plus (9,0 à 9,2 s contre 8,6, une course de chaque). La première réponse qui suit prend autant de temps qu'avant, 6,4 à 6,7 s, pendant que les caches se remplissent.

Le partage a été réglé sur un prototype, une course par ligne pour trois prompts de 2 077 jetons et un de 11 439 :

| Part des fils (trois fils) | Prompts courts | Long prompt |
|---:|---:|---:|
| 0 | 1,34 à 1,41 s | 5,92 s |
| 4/16 | 1,30 à 1,43 s | 5,64 s |
| 8/16 | 1,22 à 1,27 s | 5,44 s |
| 11/16 | 1,18 à 1,26 s | 5,74 s |
| 16/16 | 1,23 à 1,35 s | 5,46 s |

Avec la moitié des copies, deux, trois et quatre fils se valent sur les prompts courts ; quatre sont plus lents sur le long (5,6 et 5,7 s contre 5,4).

## Alternatives écartées

- **Tout confier aux fils** : ils ne donnent que 18 à 20 Go/s pendant la lecture, la carte les attend, et les programmes du tronc ralentissent d'environ 10 %.
- **Garder 7/16 des places** : avec les fils seuls, le gain n'était que de 0,01 à 0,09 s sur les prompts courts.
- **Ajouter les fils aux moteurs de copie** : non essayé. Ces moteurs remplissent déjà le bus.

## Conséquences

- Deux fils de plus travaillent pendant la lecture d'un prompt. Ils dorment le reste du temps.
- Le système ne montre la mémoire de la carte au processeur que page par page, au premier accès. Le chargement touche donc d'avance les 416 places réservées : 0,17 s à quatre fils, 0,73 s à un seul. Le faire en arrière-plan aurait laissé un fil lire une place que la carte écrit.
- Là où la mémoire que le processeur atteint manque, le cache revient à la mémoire ordinaire de la carte plutôt que de rétrécir, et les fils ne servent pas.
- Le cache d'experts de la carte est pris dans la mémoire que le processeur atteint, quand l'essai est possible.
- Seule la Radeon AI PRO R9700 a été mesurée. Ailleurs, la mesure au chargement décide. Seul Vulkan est concerné.
