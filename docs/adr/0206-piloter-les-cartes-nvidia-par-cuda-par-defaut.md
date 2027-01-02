# 0206. Piloter les cartes NVIDIA par CUDA par défaut

- **Statut** : proposée
- **Date** : 2027-01-02
- **Tickets et PR liés** : #208, #493, #403, #201 ; remplace l'[ADR 0079](0079-cuda-reste-au-choix-de-l-utilisateur.md), suit l'[ADR 0192](0192-piloter-les-puces-apple-par-metal-par-defaut.md)

## Contexte

Sans réglage, LocalMind pilotait une carte NVIDIA par Vulkan, même dans une construction qui a CUDA. L'ADR 0079 attendait dix paires du
[protocole](../inference/mesures.md). Elles ont été courues le 25 décembre 2026 : CUDA y est plus rapide, avec un écart médian entre
jetons de 0,923 fois celui de Vulkan, intervalle à 95 % de 0,907 à 0,950. Le verdict est resté `inconclusive` parce que les deux API
n'écrivent pas le même texte jusqu'au bout, ce qu'aucune mesure de plus ne changera : leurs noyaux n'ont pas les mêmes bits.

Depuis, CUDA a reçu les matrices arrondies sur six bits ([ADR 0204](0204-calculer-les-matrices-arrondies-par-cuda.md)) et le calcul des
experts d'un prompt par groupes ([ADR 0205](0205-faire-passer-les-experts-d-un-prompt-par-un-tampon.md)).

## Décision

- Quand personne n'a choisi d'API, **CUDA pilote une carte que son pilote montre**, dans une construction qui l'inclut. Metal garde les
  puces Apple, Vulkan tout le reste.
- **Vulkan reste choisi quand le plan fait vérifier par la carte les jetons de la tête MTP** : lui seul sait le faire.
- `--device-api vulkan`, ou le même réglage dans l'interface, impose Vulkan.
- Le réglage n'a plus de valeur par défaut propre au système, contrairement à ce que dit l'ADR 0192 : elle est nulle, c'est-à-dire décidée
  d'après la machine et le modèle. Les réglages affichés pour un modèle présent donnent l'API qui servira.
- **La recherche automatique essaie aussi Vulkan**, qui n'est plus forcément le point de départ. Elle le garde s'il est plus rapide. Elle
  demande à l'autre API l'arrondi du tronc en usage, et le garde : changer d'API n'éloigne donc pas les réponses du modèle. Une API sans ces
  noyaux (HIP, Direct3D 12) calcule sans arrondir. Un `--six-bit-trunk auto` explicite laisse à chaque API son propre choix.

## Mesures

GeForce RTX 4060 Ti 16 Go, Core i7-8700, 16 Go de RAM, Windows 11, pilote 617.42, Mistral 5 Nano. Le serveur de LocalMind répond à deux
prompts en alternance, chacun deux fois, 96 jetons à température 0, conversations non gardées, temps pris par le client. Chaque case
donne la première puis la seconde réponse. Un serveur par ligne, sauf CUDA sur six bits, lancé deux fois ; les deux premières lignes sont
les défauts d'après et d'avant cette ADR.

| Génération (jetons/s) | 34 jetons lus | 486 jetons lus |
|---|---:|---:|
| **CUDA, six bits** | 5,65 ; 7,62 et 5,53 ; 6,94 | 6,94 ; 7,96 et 6,00 ; 6,84 |
| **Vulkan, huit bits** | 4,31 ; 5,40 | 5,08 ; 5,32 |
| CUDA, huit bits | 5,54 ; 6,33 | 6,28 ; 6,84 |
| Vulkan, six bits | 5,19 ; 6,18 | 5,68 ; 6,44 |

| Premier jeton (s) | 34 jetons lus | 486 jetons lus |
|---|---:|---:|
| **CUDA, six bits** | 14,6 ; 5,5 et 12,2 ; 5,8 | 22,7 ; 21,6 et 23,4 ; 24,8 |
| **Vulkan, huit bits** | 14,8 ; 10,1 | 40,8 ; 42,3 |
| CUDA, huit bits | 11,1 ; 6,0 | 23,7 ; 22,1 |
| Vulkan, six bits | 11,6 ; 6,6 | 27,2 ; 26,7 |

Au même arrondi, CUDA génère plus vite que Vulkan dans toutes les cases, et rend le premier jeton plus tôt, sauf pour la toute première
demande sur six bits. L'écart est net sur huit bits, et petit devant la dispersion sur six : une bonne part du gain sur l'ancien défaut vient donc de l'arrondi, que Vulkan ne choisit pas seul sur cette carte. Ce ne sont pas les dix
paires du protocole, et aucune mesure de justesse n'a été faite ici.

## Alternatives écartées

- **Mesurer les deux API au chargement** : il faudrait ouvrir les deux et y copier des matrices, ce qui coûte des secondes. La recherche
  automatique le fait pour qui le demande.
- **Attendre un verdict `adopt`** : le protocole ne le donne que si les textes sont les mêmes.
- **Apprendre d'abord à CUDA à vérifier les jetons de la tête MTP** : c'est utile, mais cette tête n'est chargée que si la carte lit tous
  les experts ; les autres machines n'ont pas à attendre.

## Conséquences

- Les réponses changent sur une carte NVIDIA : le tronc est sur six bits et l'ordre des sommes n'est pas le même.
- Les lignes par groupe, les matrices coopératives et la liste des jetons possibles, propres à Vulkan, n'y agissent plus par défaut.
- Un choix de la recherche automatique mesuré par une version antérieure n'est plus appliqué, comme à chaque version : il faut la relancer pour CUDA.
- Une seule carte a été mesurée, sous Windows. Une carte où Vulkan serait plus rapide se corrige par le réglage ou par la recherche.
