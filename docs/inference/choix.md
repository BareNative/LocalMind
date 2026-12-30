# Les choix qui dépendent du matériel

Ce que LocalMind choisit selon la machine, comment, et ce qui ne l'est pas encore. La règle est dans l'[ADR 0170](../adr/0170-choisir-chaque-optimisation-selon-le-materiel.md). Une optimisation dont le gain dépend du matériel ajoute sa ligne ici.

## Mesurés au chargement

| Choix | API | Pour l'imposer | ADR |
|---|---|---|---|
| Nombre de jetons à partir duquel une tuile est utile | Vulkan | `LOCALMIND_TILES_FROM` | [0076](../adr/0076-prompts-vulkan-par-tuiles-a-ordre-garde.md) |
| 16 ou 32 lignes par groupe dans les produits d'un prompt, avec la lecture par lignes de cache | Vulkan | aucun moyen pour l'utilisateur | [0162](../adr/0162-croiser-plusieurs-lignes-de-tuiles-dans-les-produits-d-un-prompt.md), [0163](../adr/0163-lire-les-poids-et-les-entrees-par-lignes-de-cache-entieres.md) |
| Experts d'un prompt décodés ensemble ou un à la fois | Vulkan | `--paired-experts` | [0140](../adr/0140-decoder-les-poids-d-un-expert-deux-par-deux.md), [0164](../adr/0164-decoder-les-experts-d-un-prompt-par-quatre.md) |
| Experts absents de la carte : calculés par le processeur, ou lus par la carte dans l'arène | Vulkan | `--missing-experts` | [0101](../adr/0101-calculer-les-experts-absents-sur-la-carte.md) |
| Attention éparse d'un prompt : nombre de jetons à partir duquel peser quatre têtes ensemble | Vulkan | `LOCALMIND_FOUR_HEADS_FROM` | [0166](../adr/0166-calculer-l-attention-eparse-par-quatre-tetes.md), [0171](../adr/0171-mesurer-a-partir-de-combien-de-jetons-peser-quatre-tetes.md) |

Ces mesures ont la même forme (`lm.trials`) : un tour pour réveiller la carte, puis les deux voies en alternance, le meilleur temps de chacune, jusqu'à trois tours d'accord à 5 % près, seize au plus. Chaque choix garde sa propre marge.

## Constantes

Toutes viennent de la Radeon AI PRO R9700, sauf mention contraire.

| Choix | Valeur | Niveau visé | ADR |
|---|---|---|---|
| Part de la place donnée aux experts devinés | 2/5 | recherche automatique | [0168](../adr/0168-copier-les-experts-choisis-des-que-le-routeur-a-repondu.md) |
| Part d'un bloc copiée d'avance | 7/16, ou 13/16 avec les moteurs de copie | recherche automatique | [0125](../adr/0125-copier-d-avance-les-experts-probables-du-bloc-suivant.md), [0134](../adr/0134-copier-les-experts-par-les-moteurs-de-copie.md) |
| Files de copie employées à la fois | 2 | recherche automatique | [0125](../adr/0125-copier-d-avance-les-experts-probables-du-bloc-suivant.md) |
| Jetons d'un prompt lus ensemble | 4 096, réduits si la mémoire manque | recherche automatique (`promptChunk`) | [0155](../adr/0155-lire-les-longs-prompts-par-blocs-de-4096-jetons.md) |
| 32, 64 ou 128 jetons par groupe dans les produits | selon le nombre de jetons | au chargement | [0127](../adr/0127-prendre-jusqu-a-128-jetons-par-groupe-dans-les-produits-du-prompt.md) |
| Remplissage des caches : attente avant le prompt, taille des lots | 6 s, 64 experts | plan, selon le débit du disque | [0169](../adr/0169-remplir-les-caches-pendant-les-premieres-requetes.md) |

## D'après ce que le pilote déclare

| Choix | Ce qui décide | Pour l'imposer | Niveau visé | ADR |
|---|---|---|---|---|
| Matrices coopératives au lieu des tuiles | l'extension est là | `LOCALMIND_NO_COOPMAT` | au chargement | [0128](../adr/0128-calculer-les-experts-d-un-prompt-par-les-matrices-cooperatives.md) |
| Lignes d'une matrice par groupe | fabricant et type de carte | `--rows-per-group` ; la recherche peut le changer | au chargement | [0075](../adr/0075-une-ligne-par-groupe-sur-les-cartes-amd-dediees.md) |

Le lancement groupé des pas des jetons ([ADR 0167](../adr/0167-lancer-ensemble-les-pas-des-jetons-d-un-prompt.md)) n'est pas un choix : il allège l'enregistrement par le processeur et ne change pas le calcul de la carte.

CUDA, HIP, Metal et Direct3D 12 n'ont pas été relevés : leurs choix restent à inscrire.
