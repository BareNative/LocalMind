# Rapports de mesure du 21 décembre 2026

[Protocole](mesures.md) · [Enregistrement des routes](routes.md) · [Passage à plusieurs backends](evolution.md)

Dix paires par comparaison, niveau `quick` (deux prompts, 32 jetons chacun), température 0. Les intervalles sont à 95 % sur
le rapport B/A. Ces chiffres décrivent une machine et un jour ; ils ne valent pas pour une autre.

**Machine** : AMD Ryzen 9 3900X (12 cœurs), 92 Gio de RAM, AMD Radeon AI PRO R9700 (amdgpu, RADV, Mesa 26.2.4), Linux 7.0,
GCC 16.1, `Release`, `-march=native` (AVX2).

**Modèles** : Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`), dont la carte ne garde qu'environ la moitié des experts
(7 063 emplacements sur 14 336) ; Mistral 7B Instruct v0.3, dense, entièrement sur la carte.

## Surcoût de l'instrumentation

Une configuration comparée à elle-même, spans enregistrés dans le bras B (`--trace-overhead`).

| Course | Métrique principale | Rapport tracé / non tracé | Intervalle à 95 % |
|---|---|---:|---|
| Nano, Vulkan, avec image | écart médian entre jetons | 0,997 | 0,986 à 1,006 |
| Nano, processeur seul | secondes par jeton | 1,001 | 0,974 à 1,019 |
| 7B dense, Vulkan | écart médian entre jetons | 0,999 | 0,990 à 1,015 |

Le surcoût n'est pas distinguable du bruit : les intervalles contiennent 1, et bornent l'effet à environ 1,5 % sur la carte et
3 % sur le processeur. Une course tracée de Nano sur la carte enregistre environ 97 000 spans.

## Métriques

Médianes du bras sans trace.

| Métrique | Nano, Vulkan | Nano, processeur | 7B dense, Vulkan |
|---|---:|---:|---:|
| Premier jeton, à chaud | 5,9 s | 16,5 s | 16,8 s |
| Écart entre jetons, p50 | 96 ms | 3,4 ms | 88 ms |
| Écart entre jetons, p95 | 123 ms | 732 ms | 93 ms |
| Secondes par jeton, réponse entière | 0,42 | 0,78 | 0,61 |
| Jetons utiles par seconde | 2,36 | 1,28 | 1,64 |
| Lecture du prompt (jetons/s) | 14,7 | 11,1 | 14,0 |
| Chargement à froid | 9,6 s | 4,0 s | 5,4 s |
| Premier jeton à froid | 30,9 s | 36,1 s | 31,9 s |
| RAM, pic échantillonné | 46,9 Go | 41,8 Go | 14,4 Go |
| VRAM allouée | 31,0 Go | 0 | 14,2 Go |

- La course sur processeur charge le drafter : ses jetons arrivent par rafales, d'où un p50 très bas et un p95 élevé. Seules
  les secondes par jeton s'y comparent. Il accepte 74 % des brouillons, à 59 ms de brouillon par jeton remis.
- Les démarrages à froid sont **une seule mesure** chacun. Le second bras du 7B dense a chargé en 11,3 s contre 5,4 s : ne pas
  lire ces lignes à mieux qu'un facteur deux.
- La course de Nano sur la carte a un prompt de plus (l'image) que les deux autres : ses colonnes ne se comparent pas terme à
  terme avec elles.

## Attentes exposées

Chemin critique de la dernière course tracée de chaque comparaison. Une attente est **exposée** quand le fil qui émet les
jetons est arrêté ; elle est mesurée à l'horloge de l'hôte.

### Vulkan, Nano (96 jetons, deux prompts de texte et une image)

Les passes de lecture et de jeton durent 39,3 s, dont **35,5 s d'attentes exposées**.

| Attente | Temps |
|---|---:|
| Calcul de la carte : mélangeurs, experts partagés, tête, jeton entier | 23,8 s |
| Calcul de la carte : experts routés | 4,1 s |
| Transferts de poids d'experts vers la carte (29,6 Go) | 4,1 s |
| Autres attentes de la file des experts | 3,6 s |

Le temps que la carte déclare à son horloge pour ses calculs est bien plus court (environ 6 s au total) que les attentes de
l'hôte sur la file de calcul (27,9 s). Les deux horloges ne se soustraient pas ([ADR 0039](../adr/0039-spans-et-deux-horloges.md)) ;
l'écart dit seulement qu'une attente comprend la soumission et le réveil, pas uniquement le calcul.

### Processeur seul, Nano

Les attentes exposées sont nulles aux arrondis près (13 µs, sur le fil auxiliaire) : le fil qui émet les jetons calcule
lui-même. Le temps est dans le travail, d'abord les experts routés puis les experts partagés. Les lectures de poids à travers
les fichiers mappés sont des défauts de page, comptés dans ce travail et **non vus** comme attente de stockage.

### Vulkan, 7B dense

36,9 s d'attentes exposées, toutes sur le calcul de la carte : 30,8 s sur la couche à propagation avant (segment
`sharedExpert`) et 6,0 s sur l'attention (`sparseAttention`). Ces noms sont ceux des segments de Nano. Le moteur dense ne
relève pas de durées à l'horloge de la carte : son rapport n'a que des temps de l'hôte.

## Mesuré, compté, estimé

Les temps et les rapports ci-dessus sont mesurés. La RAM est échantillonnée, la VRAM et les octets transférés sont comptés par
le moteur. Aucune figure de ces tableaux n'est estimée ([détail](mesures.md#mesuré-compté-estimé)).

## Vérification spéculative

`--mtp off --against mtp=on` sur Nano, Vulkan.

| Métrique | Sans drafter | Avec drafter | Rapport | Intervalle à 95 % |
|---|---:|---:|---:|---|
| Secondes par jeton (principale) | 0,492 | 0,492 | 0,994 | 0,983 à 1,011 |
| Jetons utiles par seconde | 2,03 | 2,03 | 1,006 | 0,989 à 1,017 |
| Premier jeton, à chaud | 12,3 s | 12,5 s | 1,008 | 0,995 à 1,028 |

Le drafter accepte 78 % des brouillons, à 4,4 ms de brouillon par jeton remis, et ne change pas la vitesse d'une réponse :
`inconclusive`. La vérification et le retour arrière ne sont pas chronométrés à part.

**Sorties non reproductibles.** Les deux bras sont `stable: false` : d'un chargement à l'autre, la même configuration n'écrit
pas toujours les mêmes jetons, et les deux bras divergent entre eux (prompt `code`, jeton 29). Avec une résidence partielle,
qui calcule un expert, la carte ou le processeur, change les derniers bits
([ADR 0025](../adr/0025-mtp-quand-la-carte-ne-garde-qu-une-partie-des-experts.md), #118), et le nombre d'emplacements
d'experts varie d'un chargement à l'autre (de 6 925 à 7 063 observés). La part de chaque cause n'a pas été isolée. Les
comparaisons à un seul chargement (les courses de surcoût ci-dessus) sont restées stables.

## Ce qui n'est pas couvert

- **GGUF dense** : aucun modèle de ce format pris en charge par le moteur n'est présent sur la machine. Seul le petit fichier
  des tests l'exerce.
- **Résidence MoE complète** : Nano demande environ 45 Gio d'experts, la carte en a 32 en tout. Seul le checkpoint synthétique
  des tests met tous ses experts sur la carte.
- **Vision** : mesurée avec une image de synthèse de 224 pixels de côté ; la tour n'y compte presque pas.
- **Énergie, fréquences, température** : non relevées.

## Reproduire

```
localmind --benchmark <Nano> --trace-overhead --with-image
localmind --benchmark <Nano> --cpu --trace-overhead
localmind --benchmark <Nano> --mtp off --against mtp=on
localmind --benchmark mistralai/Mistral-7B-Instruct-v0.3 --trace-overhead
```
